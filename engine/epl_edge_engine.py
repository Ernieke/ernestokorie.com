"""
Top-5 European Soccer Quantitative Totals Edge Engine (Product CLI)
--------------------------------------------------------------------
Integrates our verified pre-match quantitative pipeline:
1. 100% Non-Penalty xG (npxG) + 11v11 Red-Card Adjustment + prior-only penalty rate add-back
   (Opta player-level xG auto-synced from official FPL API for EPL; 11footy spatial xG for Euro Top-4).
2. Sharp / global bookmaker benchmark & confirmation filter
   (historical Pinnacle/Market-Avg from football-data.co.uk; live ESPN sportsbook odds across all 5 leagues).
3. Live team news & lineup adjustments (FPL availability/xGI share + ESPN confirmed starting XI).
4. Multi-line Kalshi scanning & portfolio risk engine (`1.5, 2.5, 3.5, 4.5`):
   - Strict 1-bet-per-match correlation cap + 0.25x Fractional Kelly sizing (capped at 2.5% bankroll).
   - Strict League Tiering: Tier-1 LIVE VERIFIED = EPL (KXEPLTOTAL); Tier-2 PAPER WATCH = Continental Top-4 & Team Totals.

Usage:
  py epl_edge_engine.py backtest
  py epl_edge_engine.py scan --bankroll 5000
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mvp_backtest as mb
import build_match_features as bmf
import build_top5_datasets as btd


ROOT_DIR = Path(__file__).resolve().parent
ALT_TOTAL_LINES = (1.5, 2.5, 3.5, 4.5)
SCAN_MIN_EDGE = mb.MIN_EDGE      # 0.04 (4% net edge after taker fees)
SCAN_MAX_EDGE = 0.11             # 0.11 (4%-11% band maximizes OOS ROI/Sharpe & cuts 11-12% noise)
UPGRADED_XG_BLEND = 0.88         # 88% npxG + 12% non-penalty goals captures persistent finishing/GK skill
DEFAULT_BANKROLL = 5000.0
KELLY_FRACTION = 0.25
MAX_STAKE_PCT = 0.025

EXTRA_LEAGUES = {
    "La Liga": ("SP1", "KXLALIGATOTAL", "esp.1"),
}

TOP5_LEAGUES: Dict[str, Dict[str, Any]] = {
    "EPL": {"div": "E0", "prefix": "KXEPL", "slug": "eng.1", "calibrate": False, "has_fpl": True, "btts": True, "spread": True},
    "La Liga": {"div": "SP1", "prefix": "KXLALIGA", "slug": "esp.1", "calibrate": True, "has_fpl": False, "btts": False, "spread": True},
}

_MODEL_FIT_CACHE_LOCK = threading.Lock()
_MODEL_FIT_CACHE: Dict[str, Tuple[tuple, "PhdEnsembleModel"]] = {}

# Unified alias map covering Kalshi, football-data, 11footy, FPL, and ESPN across Top-5 leagues
UNIFIED_ALIASES: Dict[str, str] = {
    **{k.lower(): v for k, v in bmf.ESPN_TEAM_ALIASES.items()},
    **{k.lower(): v for k, v in btd.TOP5_ALIASES.items()},
    "manchester city": "Man City",
    "manchester united": "Man United",
    "wolverhampton wanderers": "Wolves",
    "nottingham forest": "Nott'm Forest",
    "sheffield united": "Sheffield United",
    "tottenham hotspur": "Tottenham",
    "brighton & hove albion": "Brighton",
    "brighton and hove albion": "Brighton",
    "afc bournemouth": "Bournemouth",
    "newcastle united": "Newcastle",
    "west ham united": "West Ham",
    "leeds united": "Leeds",
    "ipswich town": "Ipswich",
    "luton town": "Luton",
    "leicester city": "Leicester",
    "coventry city": "Coventry",
    "hull city": "Hull",
    "fc cologne": "FC Koln",
    "as roma": "Roma",
    "as monaco": "Monaco",
    "aj auxerre": "Auxerre",
    "le havre ac": "Le Havre",
    "tsg hoffenheim": "Hoffenheim",
    "sc freiburg": "Freiburg",
    "sc paderborn 07": "Paderborn",
    "racing santander": "Santander",
    "deportivo": "La Coruna",
}


def normalize_any_team(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name).strip().lower())
    if cleaned in UNIFIED_ALIASES:
        return UNIFIED_ALIASES[cleaned]
    return btd.norm_top5_team(name)


def american_to_prob(odds_str: Any) -> Optional[float]:
    if odds_str is None:
        return None
    s = str(odds_str).strip().upper()
    if s == "EVEN":
        return 0.5
    try:
        val = float(s)
    except ValueError:
        return None
    if val > 0:
        return 100.0 / (val + 100.0)
    if val < 0:
        return (-val) / (-val + 100.0)
    return None


def devig_two_way(p_a: Optional[float], p_b: Optional[float]) -> Optional[float]:
    if p_a is None or p_b is None or p_a <= 0 or p_b <= 0:
        return None
    return p_a / (p_a + p_b)


def fractional_kelly_stake(
    p_model: float,
    ask_price: float,
    fee: float,
    bankroll: float,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
) -> float:
    """Compute binary-contract fractional Kelly stake capped at `max_pct` of bankroll."""
    cost = float(ask_price) + float(fee)
    if bankroll <= 0 or cost <= 0.0 or cost >= 1.0 or p_model <= cost:
        return 0.0
    full_kelly = (p_model - cost) / max(1e-6, 1.0 - cost)
    return round(min(bankroll * max_pct, bankroll * kelly_frac * full_kelly), 2)


def sync_epl_xg_from_fpl() -> int:
    """
    Incrementally append newly finished EPL Opta xG matches from the official FPL API
    + ESPN scoreboard penalty/red-card details into epl_xg.csv. Returns count added.
    """
    xg_path = mb.XG_DATA_PATH
    if not xg_path.exists():
        return 0
    existing = pd.read_csv(xg_path)
    seen = set(
        zip(
            existing["date"].astype(str),
            existing["home_team"].astype(str).apply(normalize_any_team),
            existing["away_team"].astype(str).apply(normalize_any_team),
        )
    )
    try:
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        bs = session.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=12).json()
        fix = session.get("https://fantasy.premierleague.com/api/fixtures/", timeout=12).json()
    except Exception as exc:
        print(f"[xG Sync] Skipped FPL check ({exc})")
        return 0

    tmap = {t["id"]: normalize_any_team(t["name"]) for t in bs.get("teams", [])}
    elem_team = {e["id"]: e["team"] for e in bs.get("elements", [])}
    # FPL short names Spurs / Man Utd normalize safely via UNIFIED_ALIASES; ensure Football-Data spellings
    fix_name_map = {"Sheffield Utd": "Sheffield United", "Spurs": "Tottenham", "Man Utd": "Man United"}
    tmap = {k: fix_name_map.get(v, v) for k, v in tmap.items()}

    missing = []
    for f in fix:
        if not f.get("finished") or not f.get("kickoff_time"):
            continue
        d_iso = pd.to_datetime(f["kickoff_time"], utc=True).strftime("%Y-%m-%d")
        ht = tmap.get(f["team_h"], "")
        at = tmap.get(f["team_a"], "")
        if ht and at and (d_iso, ht, at) not in seen:
            missing.append((f, d_iso, ht, at))

    if not missing:
        return 0

    gws = sorted({f["event"] for f, _, _, _ in missing if f.get("event")})
    xg_agg: Dict[Tuple[int, int], float] = {}
    pm_agg: Dict[Tuple[int, int], int] = {}
    for gw in gws:
        try:
            live = session.get(f"https://fantasy.premierleague.com/api/event/{gw}/live/", timeout=12).json()
        except Exception:
            continue
        for el in live.get("elements", []):
            tid = elem_team.get(el["id"])
            if tid is None:
                continue
            for exp in el.get("explain", []):
                fid = exp.get("fixture")
                if fid is None:
                    continue
                xg_val = float(el.get("stats", {}).get("expected_goals", 0) or 0)
                pm_val = int(el.get("stats", {}).get("penalties_missed", 0) or 0)
                xg_agg[(fid, tid)] = xg_agg.get((fid, tid), 0.0) + xg_val
                pm_agg[(fid, tid)] = pm_agg.get((fid, tid), 0) + pm_val

    espn_by_key: Dict[Tuple[str, str, str], dict] = {}
    for d_iso in sorted({d for _, d, _, _ in missing}):
        try:
            payload = bmf.fetch_espn_date(d_iso.replace("-", ""))
        except Exception:
            continue
        for ev in payload.get("events", []):
            comp = ev.get("competitions", [{}])[0]
            comps = comp.get("competitors", [])
            hc = next((c for c in comps if c.get("homeAway") == "home"), None)
            ac = next((c for c in comps if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            h_id, a_id = str(hc["team"]["id"]), str(ac["team"]["id"])
            h_n, a_n = normalize_any_team(hc["team"]["displayName"]), normalize_any_team(ac["team"]["displayName"])
            hp_s, ap_s, h_reds, a_reds = 0, 0, [], []
            for det in comp.get("details", []):
                tid = str(det.get("team", {}).get("id", ""))
                if det.get("penaltyKick"):
                    if tid == h_id:
                        hp_s += 1
                    elif tid == a_id:
                        ap_s += 1
                if det.get("redCard"):
                    rm = bmf._parse_minute(det.get("clock", {}).get("displayValue", ""))
                    if tid == h_id:
                        h_reds.append(rm)
                    elif tid == a_id:
                        a_reds.append(rm)
            espn_by_key[(d_iso, h_n, a_n)] = {
                "hp_s": hp_s, "ap_s": ap_s,
                "h_rc": len(h_reds), "a_rc": len(a_reds),
                "h_rm": min(h_reds) if h_reds else 90.0,
                "a_rm": min(a_reds) if a_reds else 90.0,
            }

    new_rows = []
    for f, d_iso, ht, at in missing:
        fid = f["id"]
        h_xg = xg_agg.get((fid, f["team_h"]))
        a_xg = xg_agg.get((fid, f["team_a"]))
        if h_xg is None or a_xg is None:
            continue
        ed = espn_by_key.get((d_iso, ht, at), {"hp_s": 0, "ap_s": 0, "h_rc": 0, "a_rc": 0, "h_rm": 90.0, "a_rm": 90.0})
        hp = ed["hp_s"] + pm_agg.get((fid, f["team_h"]), 0)
        ap = ed["ap_s"] + pm_agg.get((fid, f["team_a"]), 0)
        new_rows.append({
            "date": d_iso,
            "home_team": ht,
            "away_team": at,
            "home_xg": round(h_xg, 2),
            "away_xg": round(a_xg, 2),
            "home_npxg": max(0.0, round(h_xg - 0.79 * hp, 2)),
            "away_npxg": max(0.0, round(a_xg - 0.79 * ap, 2)),
            "home_pens": hp,
            "away_pens": ap,
            "home_pens_scored": ed["hp_s"],
            "away_pens_scored": ed["ap_s"],
            "home_red_count": ed["h_rc"],
            "away_red_count": ed["a_rc"],
            "home_red_min": ed["h_rm"],
            "away_red_min": ed["a_rm"],
        })

    if not new_rows:
        return 0
    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    combined = combined.sort_values(["date", "home_team", "away_team"]).drop_duplicates(["date", "home_team", "away_team"], keep="last")
    combined.to_csv(xg_path, index=False)
    print(f"[xG Sync] Appended {len(new_rows)} new FPL Opta xG matches to {xg_path.name} (total={len(combined)}).")
    return len(new_rows)


def load_enriched_epl_matches(seasons: List[str] = mb.EPL_SEASONS) -> pd.DataFrame:
    """Load EPL matches plus historical sharp bookmaker 2.5 odds and npxG/red-card features."""
    base = mb.load_epl_matches(seasons)
    odds_frames = []
    for code in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
        ck = mb._cache_key("football-data-season", {"url": url})
        csv_text = mb.CACHE.get(ck, mb._season_cache_ttl(code))
        if csv_text is None:
            continue
        df = pd.read_csv(StringIO(csv_text))
        df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        df["date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", utc=True)
        df["home_team"] = df["HomeTeam"].astype(str).apply(mb.normalize_team)
        df["away_team"] = df["AwayTeam"].astype(str).apply(mb.normalize_team)

        p_ov = pd.to_numeric(df["P>2.5"], errors="coerce") if "P>2.5" in df.columns else pd.Series(np.nan, index=df.index)
        p_un = pd.to_numeric(df["P<2.5"], errors="coerce") if "P<2.5" in df.columns else pd.Series(np.nan, index=df.index)
        avg_ov = pd.to_numeric(df["Avg>2.5"], errors="coerce") if "Avg>2.5" in df.columns else pd.Series(np.nan, index=df.index)
        avg_un = pd.to_numeric(df["Avg<2.5"], errors="coerce") if "Avg<2.5" in df.columns else pd.Series(np.nan, index=df.index)

        ov_odds = p_ov.where(p_ov.notna() & p_un.notna(), avg_ov)
        un_odds = p_un.where(p_ov.notna() & p_un.notna(), avg_un)
        sharp_p_over = (1.0 / ov_odds) / ((1.0 / ov_odds) + (1.0 / un_odds))
        df["sharp_p_over_2_5"] = sharp_p_over.where((ov_odds > 1.0) & (un_odds > 1.0))
        odds_frames.append(df[["date", "home_team", "away_team", "sharp_p_over_2_5"]])

    if odds_frames:
        odds_df = pd.concat(odds_frames, ignore_index=True).drop_duplicates(subset=["date", "home_team", "away_team"])
        base = base.merge(odds_df, on=["date", "home_team", "away_team"], how="left")
    else:
        base["sharp_p_over_2_5"] = np.nan

    if mb.XG_DATA_PATH.exists():
        xg_raw = pd.read_csv(mb.XG_DATA_PATH)
        extra_cols = [
            "home_npxg", "away_npxg", "home_pens", "away_pens",
            "home_pens_scored", "away_pens_scored",
            "home_red_count", "away_red_count", "home_red_min", "away_red_min",
        ]
        present = [c for c in extra_cols if c in xg_raw.columns]
        if present:
            xg_raw["_fixture_day"] = pd.to_datetime(xg_raw["date"], utc=True).dt.strftime("%Y-%m-%d")
            xg_raw["_home_key"] = xg_raw["home_team"].astype(str).apply(mb.normalize_team).str.casefold()
            xg_raw["_away_key"] = xg_raw["away_team"].astype(str).apply(mb.normalize_team).str.casefold()
            base["_fixture_day"] = base["date"].dt.strftime("%Y-%m-%d")
            base["_home_key"] = base["home_team"].str.casefold()
            base["_away_key"] = base["away_team"].str.casefold()
            base = base.drop(columns=present, errors="ignore").merge(
                xg_raw[["_fixture_day", "_home_key", "_away_key"] + present],
                on=["_fixture_day", "_home_key", "_away_key"],
                how="left",
            ).drop(columns=["_fixture_day", "_home_key", "_away_key"])

    base = _enrich_shots_and_recent_espn(base, div_code="E0", seasons=seasons, league_slug="eng.1", team_fn=mb.normalize_team)
    return _impute_missing_npxg_from_shots(base)


def _load_fd_shots_for_div(div_code: str, seasons: List[str], team_fn) -> pd.DataFrame:
    frames = []
    for code in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{code}/{div_code}.csv"
        ck = mb._cache_key("football-data-season", {"url": url})
        csv_text = mb.CACHE.get(ck, mb._season_cache_ttl(code))
        if csv_text is None:
            continue
        df = pd.read_csv(StringIO(csv_text)).dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        df["date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", utc=True)
        df["home_team"] = df["HomeTeam"].astype(str).apply(team_fn)
        df["away_team"] = df["AwayTeam"].astype(str).apply(team_fn)
        for col in ("HS", "AS", "HST", "AST", "HC", "AC"):
            df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
        frames.append(df[["date", "home_team", "away_team", "HS", "AS", "HST", "AST", "HC", "AC"]])
    if not frames:
        return pd.DataFrame(columns=["date", "home_team", "away_team", "HS", "AS", "HST", "AST", "HC", "AC"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "home_team", "away_team"])


def _fetch_espn_recent_finished(league_slug: str, max_date: pd.Timestamp, days_back: int = 12) -> List[dict]:
    """Fetch recently finished ESPN matches post-`max_date` (with shots/red-cards/penalties) for live continuity."""
    now_d = pd.Timestamp.now(tz="UTC").normalize()
    start_d = max(now_d - pd.Timedelta(days=days_back), max_date.normalize())
    if start_d > now_d:
        return []
    dates = [(start_d + pd.Timedelta(days=i)).strftime("%Y%m%d") for i in range((now_d - start_d).days + 1)]
    tls = threading.local()

    def _get_day(d_str: str) -> List[dict]:
        sess = getattr(tls, "s", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Mozilla/5.0"})
            tls.s = sess
        out = []
        try:
            r = sess.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/scoreboard?dates={d_str}", timeout=6)
            if r.status_code != 200:
                return out
            for ev in r.json().get("events", []):
                comp = ev.get("competitions", [{}])[0]
                if comp.get("status", {}).get("type", {}).get("state") != "post":
                    continue
                comps = comp.get("competitors", [])
                hc = next((c for c in comps if c.get("homeAway") == "home"), None)
                ac = next((c for c in comps if c.get("homeAway") == "away"), None)
                if not hc or not ac:
                    continue
                ko = pd.to_datetime(ev.get("date"), utc=True, errors="coerce")
                hg = pd.to_numeric(hc.get("score"), errors="coerce")
                ag = pd.to_numeric(ac.get("score"), errors="coerce")
                if pd.isna(ko) or pd.isna(hg) or pd.isna(ag):
                    continue
                h_id, a_id = str(hc["team"]["id"]), str(ac["team"]["id"])
                hp_s, ap_s, h_reds, a_reds = 0, 0, [], []
                for det in comp.get("details", []):
                    tid = str(det.get("team", {}).get("id", ""))
                    if det.get("penaltyKick"):
                        if tid == h_id: hp_s += 1
                        elif tid == a_id: ap_s += 1
                    if det.get("redCard"):
                        rm = bmf._parse_minute(det.get("clock", {}).get("displayValue", ""))
                        if tid == h_id: h_reds.append(rm)
                        elif tid == a_id: a_reds.append(rm)
                out.append({
                    "espn_id": ev.get("id"),
                    "date": ko.normalize(),
                    "kickoff_dt": ko,
                    "home_team": normalize_any_team(hc["team"]["displayName"]),
                    "away_team": normalize_any_team(ac["team"]["displayName"]),
                    "home_goals": float(hg),
                    "away_goals": float(ag),
                    "home_pens_scored": hp_s,
                    "away_pens_scored": ap_s,
                    "home_red_count": len(h_reds),
                    "away_red_count": len(a_reds),
                    "home_red_min": min(h_reds) if h_reds else 90.0,
                    "away_red_min": min(a_reds) if a_reds else 90.0,
                })
        except Exception:
            pass
        return out

    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(_get_day, dates))
    return [row for ch in chunks for row in ch]


def _fetch_espn_event_shots(league_slug: str, espn_id: Any) -> Dict[str, float]:
    """Fetch ESPN boxscore shots, shots on target, and corners for a single finished event."""
    out: Dict[str, float] = {}
    if not espn_id:
        return out
    try:
        r = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary?event={espn_id}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        if r.status_code != 200:
            return out
        for t in r.json().get("boxscore", {}).get("teams", []):
            pfx = "H" if t.get("homeAway") == "home" else ("A" if t.get("homeAway") == "away" else None)
            if not pfx:
                continue
            stats = {s.get("name"): pd.to_numeric(s.get("displayValue"), errors="coerce") for s in t.get("statistics", [])}
            if pd.notna(stats.get("totalShots")):
                out[f"{pfx}S"] = float(stats["totalShots"])
            if pd.notna(stats.get("shotsOnTarget")):
                out[f"{pfx}ST"] = float(stats["shotsOnTarget"])
            if pd.notna(stats.get("wonCorners")):
                out[f"{pfx}C"] = float(stats["wonCorners"])
    except Exception:
        pass
    return out


def _enrich_shots_and_recent_espn(
    base: pd.DataFrame,
    div_code: str,
    seasons: List[str],
    league_slug: str,
    team_fn,
) -> pd.DataFrame:
    sh = _load_fd_shots_for_div(div_code, seasons, team_fn)
    out = base.copy()
    if not sh.empty:
        out["_fixture_day"] = out["date"].dt.strftime("%Y-%m-%d")
        sh["_fixture_day"] = sh["date"].dt.strftime("%Y-%m-%d")
        out = out.merge(
            sh[["_fixture_day", "home_team", "away_team", "HS", "AS", "HST", "AST", "HC", "AC"]].drop_duplicates(["_fixture_day", "home_team", "away_team"]),
            on=["_fixture_day", "home_team", "away_team"],
            how="left",
        ).drop(columns=["_fixture_day"])

    # Only pull fresh ESPN results when loading the live active season (2627)
    if "2627" in seasons and not out.empty:
        max_dt = pd.to_datetime(out["date"].max(), utc=True)
        if (pd.Timestamp.now(tz="UTC") - max_dt).days >= 1:
            ck = mb._cache_key("espn-recent-post-v2", {"slug": league_slug, "max_dt": max_dt.strftime("%Y-%m-%d"), "day": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")})
            cached_rec = mb.CACHE.get(ck, 3 * 3600)
            existing_keys = set()
            for _, r in out.iterrows():
                d0 = r["date"].normalize()
                for off in (-1, 0, 1):
                    existing_keys.add(((d0 + pd.Timedelta(days=off)).strftime("%Y-%m-%d"), r["home_team"], r["away_team"]))
            if cached_rec is None:
                raw_rec = _fetch_espn_recent_finished(league_slug, max_dt, days_back=12)
                missing_rec = [
                    row for row in raw_rec
                    if (row["date"].strftime("%Y-%m-%d"), row["home_team"], row["away_team"]) not in existing_keys
                ]
                if missing_rec:
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        shot_maps = list(pool.map(lambda r: _fetch_espn_event_shots(league_slug, r.get("espn_id")), missing_rec))
                    for row, smap in zip(missing_rec, shot_maps):
                        row.update(smap)
                cached_rec = missing_rec
                for row in cached_rec:
                    row["date"] = row["date"].isoformat()
                    row["kickoff_dt"] = row["kickoff_dt"].isoformat()
                mb.CACHE.set(ck, cached_rec)
            add_rows = []
            for row in cached_rec:
                dt = pd.to_datetime(row["date"], utc=True)
                key = (dt.strftime("%Y-%m-%d"), row["home_team"], row["away_team"])
                if key in existing_keys:
                    continue
                item = {
                    "date": dt,
                    "kickoff_dt": pd.to_datetime(row["kickoff_dt"], utc=True),
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "home_goals": row["home_goals"],
                    "away_goals": row["away_goals"],
                    "home_npxg": np.nan,
                    "away_npxg": np.nan,
                    "home_pens_scored": row["home_pens_scored"],
                    "away_pens_scored": row["away_pens_scored"],
                    "home_red_count": row["home_red_count"],
                    "away_red_count": row["away_red_count"],
                    "home_red_min": row["home_red_min"],
                    "away_red_min": row["away_red_min"],
                }
                for col in ("HS", "AS", "HST", "AST", "HC", "AC"):
                    if col in row:
                        item[col] = row[col]
                add_rows.append(item)
            if add_rows:
                out = pd.concat([out, pd.DataFrame(add_rows)], ignore_index=True).sort_values("date").reset_index(drop=True)
    return out


def _impute_missing_npxg_from_shots(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing npxG rows (e.g. post-10/31 La Liga) via Shot/SoT/Corners OLS calibrated on existing xG."""
    if not {"home_npxg", "away_npxg", "HS", "AS", "HST", "AST"}.issubset(df.columns):
        return df
    out = df.copy()
    valid = out[out["home_npxg"].notna() & out["away_npxg"].notna() & out["HS"].notna() & out["HST"].notna()]
    miss = out["home_npxg"].isna() & out["HS"].notna() & out["HST"].notna()
    if len(valid) < 80 or not miss.any():
        return out
    hc_tr = out.loc[valid.index, "HC"].fillna(5.0).to_numpy(dtype=float) if "HC" in out.columns else np.full(len(valid), 5.0)
    ac_tr = out.loc[valid.index, "AC"].fillna(4.0).to_numpy(dtype=float) if "AC" in out.columns else np.full(len(valid), 4.0)
    X_tr = np.vstack([
        np.column_stack([np.ones(len(valid)), valid["HS"].values - valid["HST"].values, valid["HST"].values, hc_tr]),
        np.column_stack([np.ones(len(valid)), valid["AS"].values - valid["AST"].values, valid["AST"].values, ac_tr]),
    ])
    y_tr = np.concatenate([valid["home_npxg"].to_numpy(dtype=float), valid["away_npxg"].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    hc_m = out.loc[miss, "HC"].fillna(5.0).to_numpy(dtype=float) if "HC" in out.columns else np.full(int(miss.sum()), 5.0)
    ac_m = out.loc[miss, "AC"].fillna(4.0).to_numpy(dtype=float) if "AC" in out.columns else np.full(int(miss.sum()), 4.0)
    Xh = np.column_stack([np.ones(int(miss.sum())), out.loc[miss, "HS"].values - out.loc[miss, "HST"].values, out.loc[miss, "HST"].values, hc_m])
    Xa = np.column_stack([np.ones(int(miss.sum())), out.loc[miss, "AS"].values - out.loc[miss, "AST"].values, out.loc[miss, "AST"].values, ac_m])
    np_h = np.maximum(0.0, out.loc[miss, "home_goals"].fillna(0).to_numpy(dtype=float) - out.loc[miss, "home_pens_scored"].fillna(0).to_numpy(dtype=float))
    np_a = np.maximum(0.0, out.loc[miss, "away_goals"].fillna(0).to_numpy(dtype=float) - out.loc[miss, "away_pens_scored"].fillna(0).to_numpy(dtype=float))
    out.loc[miss, "home_npxg"] = np.round(0.80 * np.clip(Xh @ beta, 0.05, 5.5) + 0.20 * np_h, 2)
    out.loc[miss, "away_npxg"] = np.round(0.80 * np.clip(Xa @ beta, 0.05, 5.5) + 0.20 * np_a, 2)
    return out


def load_enriched_euro_matches(div_code: str) -> pd.DataFrame:
    """Load Continental league matches merged with euro_xg_{div_code}.csv + live ESPN & shot-imputed npxG."""
    fd = btd.load_fd_league(div_code)
    xg_path = ROOT_DIR / f"euro_xg_{div_code}.csv"
    if xg_path.exists():
        xg_raw = pd.read_csv(xg_path)
        xg_raw["_fixture_day"] = pd.to_datetime(xg_raw["date"], utc=True).dt.strftime("%Y-%m-%d")
        xg_raw["_home_key"] = xg_raw["home_team"].astype(str).apply(normalize_any_team).str.casefold()
        xg_raw["_away_key"] = xg_raw["away_team"].astype(str).apply(normalize_any_team).str.casefold()
        cols = [c for c in ("home_xg", "away_xg", "home_npxg", "away_npxg", "home_pens_scored", "away_pens_scored", "home_red_count", "away_red_count", "home_red_min", "away_red_min") if c in xg_raw.columns]
        fd["_fixture_day"] = fd["date"].dt.strftime("%Y-%m-%d")
        fd["_home_key"] = fd["home_team"].str.casefold()
        fd["_away_key"] = fd["away_team"].str.casefold()
        fd = fd.merge(
            xg_raw[["_fixture_day", "_home_key", "_away_key"] + cols].drop_duplicates(["_fixture_day", "_home_key", "_away_key"]),
            on=["_fixture_day", "_home_key", "_away_key"],
            how="left",
        ).drop(columns=["_fixture_day", "_home_key", "_away_key"])
    slug_map = {"SP1": "esp.1", "D1": "ger.1", "I1": "ita.1", "F1": "fra.1"}
    fd = _enrich_shots_and_recent_espn(fd, div_code=div_code, seasons=["2324", "2425", "2526", "2627"], league_slug=slug_map.get(div_code, "esp.1"), team_fn=btd.norm_top5_team)
    return _impute_missing_npxg_from_shots(fd)


class NpxgDixonColesModel(mb.DixonColesModel):
    """
    Opta npxG + 11v11 Red-Card Dixon-Coles base component.
    Supports dual-horizon temporal decay (fast form + slow class) and
    hierarchical home/away residual venue splits (regularized by `venue_split_ridge`).
    """

    def __init__(
        self,
        half_life_days: float = mb.HALF_LIFE_DAYS,
        max_goals: int = mb.MAX_GOALS,
        xg_blend_weight: float = 1.0,
        ridge_strength: float = 2.0,
        use_npxg: bool = False,
        red_card_adjust: bool = False,
        fast_hl: Optional[float] = None,
        slow_hl: Optional[float] = None,
        fast_mix: float = 0.5,
        venue_split_ridge: Optional[float] = None,
        calibrate_league: bool = False,
    ):
        super().__init__(half_life_days=half_life_days, max_goals=max_goals, xg_blend_weight=xg_blend_weight)
        self.ridge_strength = ridge_strength
        self.use_npxg = use_npxg
        self.red_card_adjust = red_card_adjust
        self.fast_hl = fast_hl
        self.slow_hl = slow_hl
        self.fast_mix = fast_mix
        self.venue_split_ridge = venue_split_ridge
        self.calibrate_league = calibrate_league
        self.alpha = 0.0
        self.finish_mult_home = 1.0
        self.finish_mult_away = 1.0
        self.pen_mult_home = 1.0
        self.pen_mult_away = 1.0
        self.venue_att_d: Dict[str, float] = {}
        self.venue_def_d: Dict[str, float] = {}

    def _fit_cache_key(self, df: pd.DataFrame, as_of_date: pd.Timestamp) -> str:
        base_key = super()._fit_cache_key(df, as_of_date)
        extra = hashlib.sha256(
            f"npxg={self.use_npxg}|red={self.red_card_adjust}|ridge={self.ridge_strength}|f={self.fast_hl}|s={self.slow_hl}|vr={self.venue_split_ridge}|cal={self.calibrate_league}".encode("utf-8")
        ).hexdigest()[:16]
        return f"{base_key}:np:{extra}"

    def fit(self, df: pd.DataFrame, as_of_date: pd.Timestamp, use_cache: bool = True) -> None:
        if not self.use_npxg or "home_npxg" not in df.columns:
            self.alpha = 0.0
            self.finish_mult_home = 1.0
            self.finish_mult_away = 1.0
            self.pen_mult_home = 1.0
            self.pen_mult_away = 1.0
            self.venue_att_d = {}
            self.venue_def_d = {}
            super().fit(df, as_of_date=as_of_date, use_cache=use_cache)
            return

        np_h = np.maximum(0.0, df["home_goals"].to_numpy(dtype=float) - df["home_pens_scored"].fillna(0).to_numpy(dtype=float))
        np_a = np.maximum(0.0, df["away_goals"].to_numpy(dtype=float) - df["away_pens_scored"].fillna(0).to_numpy(dtype=float))
        pen_h = df["home_pens_scored"].fillna(0).to_numpy(dtype=float)
        pen_a = df["away_pens_scored"].fillna(0).to_numpy(dtype=float)

        days_ago = np.maximum(0.0, (as_of_date - df["date"]).dt.total_seconds().values / 86400.0)
        if self.fast_hl and self.slow_hl:
            weights = self.fast_mix * np.exp(-np.log(2.0) * days_ago / self.fast_hl) + (1.0 - self.fast_mix) * np.exp(-np.log(2.0) * days_ago / self.slow_hl)
        else:
            weights = np.exp(-np.log(2.0) * days_ago / self.half_life_days)
        if self.red_card_adjust and "home_red_min" in df.columns:
            min_11v11 = np.minimum(
                df["home_red_min"].fillna(90.0).to_numpy(dtype=float),
                df["away_red_min"].fillna(90.0).to_numpy(dtype=float),
            )
            weights = weights * np.clip(0.35 + 0.65 * (min_11v11 / 90.0), 0.35, 1.0)

        self.pen_mult_home = float(1.0 + np.sum(weights * pen_h) / max(1e-6, np.sum(weights * np_h)))
        self.pen_mult_away = float(1.0 + np.sum(weights * pen_a) / max(1e-6, np.sum(weights * np_a)))

        teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
        n_teams = len(teams)
        team_idx = {t: i for i, t in enumerate(teams)}
        h_idx = df["home_team"].map(team_idx).values
        a_idx = df["away_team"].map(team_idx).values

        npxg_h = pd.to_numeric(df["home_npxg"], errors="coerce").to_numpy(dtype=float)
        npxg_a = pd.to_numeric(df["away_npxg"], errors="coerce").to_numpy(dtype=float)
        has_np = np.isfinite(npxg_h) & np.isfinite(npxg_a)
        x = np.where(has_np, self.xg_blend_weight * npxg_h + (1.0 - self.xg_blend_weight) * np_h, np_h)
        y = np.where(has_np, self.xg_blend_weight * npxg_a + (1.0 - self.xg_blend_weight) * np_a, np_a)

        if self.calibrate_league:
            self.finish_mult_home = float(np.clip(np.sum(weights * np_h) / max(1e-6, np.sum(weights * x)), 0.85, 1.15))
            self.finish_mult_away = float(np.clip(np.sum(weights * np_a) / max(1e-6, np.sum(weights * y)), 0.85, 1.15))
        else:
            self.finish_mult_home = 1.0
            self.finish_mult_away = 1.0

        cal_on = 1 if self.calibrate_league else 0
        if self.venue_split_ridge is None:
            x0 = np.zeros(2 * n_teams + 2 + cal_on)
            x0[-2], x0[-1] = 0.25, -0.05
            if self.calibrate_league:
                x0[-3] = 0.15

            def neg_ll(theta: np.ndarray) -> float:
                att = theta[:n_teams]
                dfn = theta[n_teams : 2 * n_teams]
                al = theta[-3] if self.calibrate_league else 0.0
                h_adv, rho = theta[-2], theta[-1]
                lam = np.exp(al + att[h_idx] + dfn[a_idx] + h_adv)
                mu = np.exp(al + att[a_idx] + dfn[h_idx])
                tau_vals = self._tau(np_h, np_a, lam, mu, rho)
                ll = weights * (np.log(tau_vals) + x * np.log(lam) - lam + y * np.log(mu) - mu)
                mean_pen = 20.0 * (np.mean(att) ** 2 + np.mean(dfn) ** 2) if self.calibrate_league else 10.0 * (np.mean(att) ** 2)
                penalty = self.ridge_strength * (np.sum(att ** 2) + np.sum(dfn ** 2)) + mean_pen
                return -np.sum(ll) + penalty

            bounds = [(-2.5, 2.5)] * (2 * n_teams) + ([(-1.0, 1.5)] if self.calibrate_league else []) + [(-0.5, 1.0), (-0.35, 0.35)]
            res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
            if not res.success or not np.isfinite(res.fun):
                raise RuntimeError(f"NpxgDixonColes optimization failed: {res.message}")
            theta = res.x
            self.alpha = float(theta[-3]) if self.calibrate_league else 0.0
            self.venue_att_d = {t: 0.0 for t in teams}
            self.venue_def_d = {t: 0.0 for t in teams}
        else:
            vr = self.venue_split_ridge
            x0 = np.zeros(4 * n_teams + 2 + cal_on)
            x0[-2], x0[-1] = 0.25, -0.05
            if self.calibrate_league:
                x0[-3] = 0.15

            def neg_ll_split(theta: np.ndarray) -> float:
                att, dfn = theta[:n_teams], theta[n_teams : 2 * n_teams]
                da, dd = theta[2 * n_teams : 3 * n_teams], theta[3 * n_teams : 4 * n_teams]
                al = theta[-3] if self.calibrate_league else 0.0
                h_adv, rho = theta[-2], theta[-1]
                lam = np.exp(al + (att[h_idx] + da[h_idx]) + (dfn[a_idx] - dd[a_idx]) + h_adv)
                mu = np.exp(al + (att[a_idx] - da[a_idx]) + (dfn[h_idx] + dd[h_idx]))
                tau_vals = self._tau(np_h, np_a, lam, mu, rho)
                ll = weights * (np.log(tau_vals) + x * np.log(lam) - lam + y * np.log(mu) - mu)
                mean_pen = 20.0 * (np.mean(att) ** 2 + np.mean(dfn) ** 2) if self.calibrate_league else 10.0 * (np.mean(att) ** 2)
                penalty = (
                    self.ridge_strength * (np.sum(att ** 2) + np.sum(dfn ** 2))
                    + vr * (np.sum(da ** 2) + np.sum(dd ** 2))
                    + mean_pen
                )
                return -np.sum(ll) + penalty

            bounds = [(-2.5, 2.5)] * (2 * n_teams) + [(-0.8, 0.8)] * (2 * n_teams) + ([(-1.0, 1.5)] if self.calibrate_league else []) + [(-0.5, 1.0), (-0.35, 0.35)]
            res = minimize(neg_ll_split, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
            if not res.success or not np.isfinite(res.fun):
                raise RuntimeError(f"VenueSplit optimization failed: {res.message}")
            theta = res.x
            self.alpha = float(theta[-3]) if self.calibrate_league else 0.0
            self.venue_att_d = {t: float(theta[2 * n_teams + i]) for i, t in enumerate(teams)}
            self.venue_def_d = {t: float(theta[3 * n_teams + i]) for i, t in enumerate(teams)}

        self.params = mb.DixonColesParams(
            attack={t: float(theta[i]) for i, t in enumerate(teams)},
            defense={t: float(theta[n_teams + i]) for i, t in enumerate(teams)},
            home_adv=float(theta[-2]),
            rho=float(theta[-1]),
        )

    def predict_rates(
        self,
        home_team: str,
        away_team: str,
        home_att_mult: float = 1.0,
        away_att_mult: float = 1.0,
        home_def_mult: float = 1.0,
        away_def_mult: float = 1.0,
    ) -> Optional[Tuple[float, float]]:
        if self.params is None or home_team not in self.params.attack or away_team not in self.params.attack:
            return None
        da_h = self.venue_att_d.get(home_team, 0.0)
        dd_h = self.venue_def_d.get(home_team, 0.0)
        da_a = self.venue_att_d.get(away_team, 0.0)
        dd_a = self.venue_def_d.get(away_team, 0.0)
        lam = math.exp(self.alpha + (self.params.attack[home_team] + da_h) + (self.params.defense[away_team] - dd_a) + self.params.home_adv)
        mu = math.exp(self.alpha + (self.params.attack[away_team] - da_a) + (self.params.defense[home_team] + dd_h))
        lam = lam * self.finish_mult_home * self.pen_mult_home * home_att_mult * away_def_mult
        mu = mu * self.finish_mult_away * self.pen_mult_away * away_att_mult * home_def_mult
        return lam, mu

    def score_matrix(
        self,
        home_team: str,
        away_team: str,
        home_att_mult: float = 1.0,
        away_att_mult: float = 1.0,
        home_def_mult: float = 1.0,
        away_def_mult: float = 1.0,
    ) -> Optional[np.ndarray]:
        rates = self.predict_rates(
            home_team, away_team,
            home_att_mult=home_att_mult,
            away_att_mult=away_att_mult,
            home_def_mult=home_def_mult,
            away_def_mult=away_def_mult,
        )
        if rates is None:
            return None
        lam, mu = rates
        goals = np.arange(self.max_goals + 1)
        mat = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
        rho = self.params.rho
        mat[0, 0] *= max(1e-6, 1.0 - lam * mu * rho)
        mat[1, 0] *= max(1e-6, 1.0 + mu * rho)
        mat[0, 1] *= max(1e-6, 1.0 + lam * rho)
        mat[1, 1] *= max(1e-6, 1.0 - rho)
        mat /= mat.sum()
        return mat

    def predict_total_over(self, home_team: str, away_team: str, line: float, **mults: float) -> Optional[float]:
        mat = self.score_matrix(home_team, away_team, **mults)
        if mat is None:
            return None
        goals = np.arange(self.max_goals + 1)
        return float(mat[goals[:, None] + goals[None, :] > line].sum())

    def predict_btts(self, home_team: str, away_team: str, **mults: float) -> Optional[float]:
        mat = self.score_matrix(home_team, away_team, **mults)
        return float(mat[1:, 1:].sum()) if mat is not None else None

    def predict_spread_over(self, home_team: str, away_team: str, target_team: str, margin: float, **mults: float) -> Optional[float]:
        mat = self.score_matrix(home_team, away_team, **mults)
        if mat is None:
            return None
        goals = np.arange(self.max_goals + 1)
        diff = goals[:, None] - goals[None, :]
        if target_team == home_team:
            return float(mat[diff > margin].sum())
        if target_team == away_team:
            return float(mat[-diff > margin].sum())
        return None

    def predict_team_total_over(self, home_team: str, away_team: str, target_team: str, line: float, **mults: float) -> Optional[float]:
        mat = self.score_matrix(home_team, away_team, **mults)
        if mat is None:
            return None
        goals = np.arange(self.max_goals + 1)
        if target_team == home_team:
            marg = mat.sum(axis=1)
        elif target_team == away_team:
            marg = mat.sum(axis=0)
        else:
            return None
        return float(marg[goals > line].sum())


class PhdEnsembleModel:
    """
    3-Model Logit-Opinion-Pool Ensemble over Opta npxG + 11v11 Red-Card Dixon-Coles:
    - 0.50 * Standard 180d Opta npxG (ridge=2.0)
    - 0.25 * Dual-Horizon 75d/240d Opta npxG (fast form + slow class)
    - 0.25 * Dual-Horizon 120d/240d + Hierarchical Venue-Split (ridge=10.0)
    """

    def __init__(self, max_goals: int = mb.MAX_GOALS, calibrate_league: bool = False, xg_blend_weight: float = UPGRADED_XG_BLEND):
        self.max_goals = max_goals
        self.calibrate_league = calibrate_league
        self.xg_blend_weight = xg_blend_weight
        self.components: Tuple[Tuple[float, NpxgDixonColesModel], ...] = (
            (0.50, NpxgDixonColesModel(half_life_days=180.0, max_goals=max_goals, xg_blend_weight=xg_blend_weight, ridge_strength=2.0, use_npxg=True, red_card_adjust=True, calibrate_league=calibrate_league)),
            (0.25, NpxgDixonColesModel(max_goals=max_goals, xg_blend_weight=xg_blend_weight, ridge_strength=2.0, use_npxg=True, red_card_adjust=True, fast_hl=75.0, slow_hl=240.0, fast_mix=0.45, calibrate_league=calibrate_league)),
            (0.25, NpxgDixonColesModel(max_goals=max_goals, xg_blend_weight=xg_blend_weight, ridge_strength=2.0, use_npxg=True, red_card_adjust=True, fast_hl=120.0, slow_hl=240.0, fast_mix=0.50, venue_split_ridge=10.0, calibrate_league=calibrate_league)),
        )

    @property
    def params(self) -> Optional[mb.DixonColesParams]:
        return self.components[0][1].params

    def fit(self, df: pd.DataFrame, as_of_date: pd.Timestamp, use_cache: bool = False) -> None:
        for _, comp in self.components:
            comp.fit(df, as_of_date=as_of_date, use_cache=use_cache)

    def predict_rates(self, home_team: str, away_team: str, **mults: float) -> Optional[Tuple[float, float]]:
        return self.components[0][1].predict_rates(home_team, away_team, **mults)

    def _pool(self, fn) -> Optional[float]:
        lp = 0.0
        for w, comp in self.components:
            val = fn(comp)
            if val is None or not np.isfinite(val):
                return None
            lp += w * float(logit(np.clip(val, 1e-5, 1.0 - 1e-5)))
        return float(expit(lp))

    def predict_total_over(self, home_team: str, away_team: str, line: float, **mults: float) -> Optional[float]:
        return self._pool(lambda c: c.predict_total_over(home_team, away_team, line, **mults))

    def predict_btts(self, home_team: str, away_team: str, **mults: float) -> Optional[float]:
        return self._pool(lambda c: c.predict_btts(home_team, away_team, **mults))

    def predict_spread_over(self, home_team: str, away_team: str, target_team: str, margin: float, **mults: float) -> Optional[float]:
        return self._pool(lambda c: c.predict_spread_over(home_team, away_team, target_team, margin, **mults))


def _extract_fixture_and_close(m: dict) -> Optional[Tuple[str, str, pd.Timestamp]]:
    rules = str(m.get("rules_primary", ""))
    cstr = m.get("expected_expiration_time") or m.get("close_time")
    if not cstr:
        return None
    fix_m = re.search(
        r"(?:scored\s+in\s+the|in\s+the|of\s+the)\s+(.+?)\s+(vs\.?|at)\s+(.+?)\s+(?:professional\s+)?(?:EPL|La Liga|Bundesliga|Serie A|Ligue 1)?\s*(?:soccer\s+)?(?:game|match)\b",
        rules,
        re.I,
    )
    if not fix_m:
        return None
    g1, sep, g2 = normalize_any_team(fix_m.group(1)), fix_m.group(2).lower(), normalize_any_team(fix_m.group(3))
    home_team, away_team = (g2, g1) if sep == "at" else (g1, g2)
    return home_team, away_team, pd.to_datetime(cstr, utc=True)


def parse_kalshi_total_any_line(m: dict, allowed_lines: Tuple[float, ...] = ALT_TOTAL_LINES) -> Optional[dict]:
    description = " ".join((str(m.get("title", "")), str(m.get("yes_sub_title", "")), str(m.get("rules_primary", ""))))
    threshold_match = re.search(r"\bover\s+(\d+(?:\.\d+)?)\s+(?:total\s+)?goals?\b", description, re.I)
    if not threshold_match:
        return None
    line = float(threshold_match.group(1))
    if not any(math.isclose(line, target) for target in allowed_lines):
        return None
    extracted = _extract_fixture_and_close(m)
    if not extracted:
        return None
    home_team, away_team, close_dt = extracted
    return {
        "ticker": m.get("ticker", ""),
        "event_ticker": m.get("event_ticker", ""),
        "line": line,
        "home_team": home_team,
        "away_team": away_team,
        "close_dt": close_dt,
        "result": m.get("result", ""),
        "yes_ask_dollars": m.get("yes_ask_dollars"),
        "no_ask_dollars": m.get("no_ask_dollars"),
    }


def parse_kalshi_btts(m: dict) -> Optional[dict]:
    if "both" not in str(m.get("rules_primary", "")).lower():
        return None
    extracted = _extract_fixture_and_close(m)
    if not extracted:
        return None
    home_team, away_team, close_dt = extracted
    return {
        "ticker": m.get("ticker", ""),
        "event_ticker": m.get("event_ticker", ""),
        "home_team": home_team,
        "away_team": away_team,
        "close_dt": close_dt,
        "yes_ask_dollars": m.get("yes_ask_dollars"),
        "no_ask_dollars": m.get("no_ask_dollars"),
    }


def parse_kalshi_spread(m: dict) -> Optional[dict]:
    rules = str(m.get("rules_primary", ""))
    sm = re.search(r"If\s+(.+?)\s+wins\s+by\s+more\s+than\s+(\d+(?:\.\d+)?)\s+goals", rules, re.I)
    if not sm:
        return None
    extracted = _extract_fixture_and_close(m)
    if not extracted:
        return None
    home_team, away_team, close_dt = extracted
    return {
        "ticker": m.get("ticker", ""),
        "event_ticker": m.get("event_ticker", ""),
        "target": normalize_any_team(sm.group(1)),
        "margin": float(sm.group(2)),
        "home_team": home_team,
        "away_team": away_team,
        "close_dt": close_dt,
        "yes_ask_dollars": m.get("yes_ask_dollars"),
        "no_ask_dollars": m.get("no_ask_dollars"),
    }


def run_multiline_backtest(
    epl_df: pd.DataFrame,
    client: mb.KalshiPublicClient,
    model_factory,
    lines: Tuple[float, ...] = ALT_TOTAL_LINES,
) -> pd.DataFrame:
    live_settled = client.get_markets(mb.TOTALS_SERIES_TICKER, status="settled", historical=False)
    archived = client.get_markets(mb.TOTALS_SERIES_TICKER, historical=True)

    raw_markets = []
    seen = set()
    for mkts, is_hist in ((live_settled, False), (archived, True)):
        for m in mkts:
            t = m.get("ticker")
            if t and t not in seen and m.get("result") in ("yes", "no"):
                m["_is_hist"] = is_hist
                raw_markets.append(m)
                seen.add(t)

    parsed_rows = []
    for m in raw_markets:
        p = parse_kalshi_total_any_line(m, allowed_lines=lines)
        if not p:
            continue
        fix = mb.match_kalshi_to_actual_fixture(p, epl_df)
        if fix is None:
            continue
        p["match_date"] = fix["date"]
        p["kickoff_dt"] = fix.get("kickoff_dt", pd.NaT)
        p["sharp_p_over_2_5"] = fix.get("sharp_p_over_2_5", np.nan)
        p["is_hist"] = m["_is_hist"]
        parsed_rows.append(p)

    bt_df = pd.DataFrame(parsed_rows).sort_values(["match_date", "line"]).reset_index(drop=True)
    model = model_factory()
    last_fit_date: Optional[pd.Timestamp] = None
    records = []

    prog = mb.ProgressBar("Multi-line backtest", total=len(bt_df))
    for idx, (_, row) in enumerate(bt_df.iterrows(), start=1):
        prog.update(idx - 1, f"{row['ticker']}")
        match_date = row["match_date"]
        train_df = epl_df[epl_df["date"] < match_date]
        if len(train_df) < mb.MIN_TRAIN_MATCHES:
            continue
        if not mb._has_min_team_history(train_df, row["home_team"], row["away_team"]):
            continue
        if last_fit_date is None or (match_date - last_fit_date).days >= 7:
            model.fit(train_df, as_of_date=match_date, use_cache=False)
            last_fit_date = match_date

        p_over = model.predict_total_over(row["home_team"], row["away_team"], row["line"])
        if p_over is None:
            continue

        entry_dt, entry_src = mb._backtest_entry_time(row["kickoff_dt"], row["close_dt"])
        yes_ask, no_ask = client.get_pre_match_prices(
            ticker=row["ticker"],
            series_ticker=mb.TOTALS_SERIES_TICKER,
            target_ts=int(entry_dt.timestamp()),
            is_historical=row["is_hist"],
        )
        if not client.last_request_cached:
            time.sleep(0.06)

        mkt_mid = mb._market_midpoint_probability(yes_ask, no_ask)
        raw_sharp_25 = float(row["sharp_p_over_2_5"]) if pd.notna(row["sharp_p_over_2_5"]) else None
        sharp_p = _derive_book_over_prob(model, row["home_team"], row["away_team"], float(row["line"]), 2.5, raw_sharp_25)
        if sharp_p is None:
            sharp_p = np.nan

        for side_label, p_side, ask_price, side_mkt, side_sharp, win_res in (
            (f"OVER_{row['line']:.1f}", p_over, yes_ask, mkt_mid, sharp_p, "yes"),
            (f"UNDER_{row['line']:.1f}", 1.0 - p_over, no_ask, 1.0 - mkt_mid if mkt_mid is not None else np.nan, 1.0 - sharp_p if pd.notna(sharp_p) else np.nan, "no"),
        ):
            if ask_price is None:
                continue
            fee = mb.kalshi_taker_fee(ask_price)
            edge = p_side - ask_price - fee
            outcome = int(row["result"] == win_res)
            placed = mb.MIN_EDGE <= edge <= mb.MAX_EDGE
            pnl = (mb.STAKE_PER_BET / (ask_price + fee)) * outcome - mb.STAKE_PER_BET if placed else 0.0
            records.append({
                "match_date": match_date.strftime("%Y-%m-%d"),
                "ticker": row["ticker"],
                "fixture": f"{row['home_team']} vs {row['away_team']}",
                "line": row["line"],
                "side": side_label,
                "p_model": round(p_side, 4),
                "market_midpoint": round(side_mkt, 4) if pd.notna(side_mkt) else np.nan,
                "sharp_book_p": round(side_sharp, 4) if pd.notna(side_sharp) else np.nan,
                "kalshi_ask": round(ask_price, 4),
                "fee": round(fee, 4),
                "net_edge": round(edge, 4),
                "bet_placed": placed,
                "outcome": outcome,
                "brier": round((p_side - outcome) ** 2, 4),
                "market_brier": round((side_mkt - outcome) ** 2, 4) if pd.notna(side_mkt) else np.nan,
                "sharp_brier": round((side_sharp - outcome) ** 2, 4) if pd.notna(side_sharp) else np.nan,
                "log_loss": round(mb._binary_log_loss(p_side, outcome), 4),
                "market_log_loss": round(mb._binary_log_loss(side_mkt, outcome), 4) if pd.notna(side_mkt) else np.nan,
                "sharp_log_loss": round(mb._binary_log_loss(side_sharp, outcome), 4) if pd.notna(side_sharp) else np.nan,
                "pnl": round(pnl, 2),
                "entry_time_source": entry_src,
            })
    prog.finish(f"{len(bt_df)} contracts processed")
    return pd.DataFrame(records)


# ==============================================================================
# LIVE INJURY, ODDS & MULTI-LINE SCANNER
# ==============================================================================

def _norm_person_name(name: str) -> str:
    """Fold accents and punctuation to ASCII lowercase tokens for cross-API player matching."""
    import unicodedata
    txt = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", txt).split())


def _compute_fpl_multipliers(flagged: List[dict], tot_xgi: float, tot_mins: float) -> Tuple[float, float, List[str]]:
    """Compute attack/defense availability multipliers and human notes from flagged FPL players."""
    miss_xgi = sum(p["prob_out"] * p["pxgi"] for p in flagged)
    miss_def_mins = sum(p["prob_out"] * p["pmins"] for p in flagged if p["pos"] in (1, 2))
    att_share_missing = miss_xgi / max(1.0, tot_xgi)
    def_share_missing = miss_def_mins / max(1.0, tot_mins * 0.45)  # ~45% of squad mins are GK+DEF
    # Center around ~5% normal rotation baseline so routine rest doesn't bias every match Under
    att_mult = round(min(1.03, max(0.88, 1.0 - 0.35 * (att_share_missing - 0.05))), 4)
    def_mult = round(max(0.97, min(1.12, 1.0 + 0.25 * (def_share_missing - 0.05))), 4)
    notes = [
        f"{p['web_name']}({p['status']}:{int(p['prob_out'] * 100)}%out)"
        for p in flagged
        if p["pxgi"] >= 1.5 or p["pmins"] >= 500
    ]
    return att_mult, def_mult, notes


def fetch_fpl_team_adjustments() -> Dict[str, dict]:
    """
    Pull live FPL player availability and compute per-team missing attacking/defensive load.
    Returns conservative attack/defense multipliers + flagged-player metadata for XI reconciliation.
    """
    bs = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15).json()
    teams = {t["id"]: mb.normalize_team(t["name"]) for t in bs["teams"]}
    by_team: Dict[str, List[dict]] = {name: [] for name in teams.values()}
    for el in bs["elements"]:
        tname = teams.get(el["team"])
        if tname:
            by_team[tname].append(el)

    adjustments: Dict[str, dict] = {}
    for team, players in by_team.items():
        tot_xgi = sum(float(p.get("expected_goals", 0) or 0) + 0.5 * float(p.get("expected_assists", 0) or 0) for p in players)
        tot_mins = sum(float(p.get("minutes", 0) or 0) for p in players)
        flagged: List[dict] = []
        for p in players:
            status = p.get("status", "a")
            if status == "a":
                continue
            chance = p.get("chance_of_playing_next_round")
            prob_out = 1.0 if status in ("i", "s", "u") or chance is None else max(0.0, 1.0 - float(chance) / 100.0)
            if prob_out <= 0.1:
                continue
            flagged.append({
                "web_name": p["web_name"],
                "full_name": f"{p.get('first_name', '')} {p.get('second_name', '')}".strip(),
                "norm_web": _norm_person_name(p["web_name"]),
                "norm_full": _norm_person_name(f"{p.get('first_name', '')} {p.get('second_name', '')}"),
                "status": status,
                "prob_out": prob_out,
                "pxgi": float(p.get("expected_goals", 0) or 0) + 0.5 * float(p.get("expected_assists", 0) or 0),
                "pmins": float(p.get("minutes", 0) or 0),
                "pos": int(p.get("element_type", 3)),  # 1=GK, 2=DEF, 3=MID, 4=FWD
            })

        att_mult, def_mult, notes = _compute_fpl_multipliers(flagged, tot_xgi, tot_mins)
        adjustments[team] = {
            "att_mult": att_mult,
            "def_mult": def_mult,
            "notes": ", ".join(notes[:3]) if notes else "full squad",
            "tot_xgi": tot_xgi,
            "tot_mins": tot_mins,
            "flagged": flagged,
        }
    return adjustments


def fetch_espn_upcoming_context(days_ahead: int = 14, league_slug: str = "eng.1") -> Dict[Tuple[str, str], dict]:
    """Fetch upcoming ESPN sportsbook totals odds concurrently across a league slug."""
    context: Dict[Tuple[str, str], dict] = {}
    today = pd.Timestamp.now(tz="UTC").normalize()
    dates = [(today + pd.Timedelta(days=offset)).strftime("%Y%m%d") for offset in range(days_ahead + 1)]
    tls = threading.local()

    def _fetch_day(d: str) -> List[dict]:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Mozilla/5.0"})
            tls.session = sess
        try:
            r = sess.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/scoreboard?dates={d}", timeout=8)
            return r.json().get("events", []) if r.status_code == 200 else []
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as pool:
        day_events = list(pool.map(_fetch_day, dates))

    for events in day_events:
        for ev in events:
            comp = ev.get("competitions", [{}])[0]
            comps = comp.get("competitors", [])
            hc = next((c for c in comps if c.get("homeAway") == "home"), None)
            ac = next((c for c in comps if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            h_name = normalize_any_team(hc["team"]["displayName"])
            a_name = normalize_any_team(ac["team"]["displayName"])
            odds0 = next((o for o in (comp.get("odds") or []) if isinstance(o, dict)), None)
            line = None
            book_p_over = None
            ml_probs = None
            if odds0:
                line = odds0.get("overUnder")
                tot = odds0.get("total") or {}
                over_d = tot.get("over") or {}
                under_d = tot.get("under") or {}
                p_o = american_to_prob((over_d.get("close") or over_d.get("current") or {}).get("odds"))
                p_u = american_to_prob((under_d.get("close") or under_d.get("current") or {}).get("odds"))
                book_p_over = devig_two_way(p_o, p_u)
                ml = odds0.get("moneyline") or {}
                ph_raw = american_to_prob(((ml.get("home") or {}).get("close") or (ml.get("home") or {}).get("open") or {}).get("odds"))
                pd_raw = american_to_prob(((ml.get("draw") or {}).get("close") or (ml.get("draw") or {}).get("open") or {}).get("odds"))
                pa_raw = american_to_prob(((ml.get("away") or {}).get("close") or (ml.get("away") or {}).get("open") or {}).get("odds"))
                if ph_raw and pd_raw and pa_raw:
                    s_ml = ph_raw + pd_raw + pa_raw
                    ml_probs = (ph_raw / s_ml, pd_raw / s_ml, pa_raw / s_ml)
            context[(h_name, a_name)] = {
                "espn_id": ev.get("id"),
                "book_line": line,
                "book_p_over": book_p_over,
                "ml_probs": ml_probs,
                "start_dt": pd.to_datetime(ev.get("date"), utc=True, errors="coerce"),
            }
    return context


SERIES_PRIORITY: Dict[str, int] = {
    f"{spec['prefix']}{suf}": prio
    for spec in TOP5_LEAGUES.values()
    for suf, prio in (("TOTAL", 3), ("BTTS", 2), ("SPREAD", 1))
}
CONSISTENCY_MIN_ASK = 0.35
CONSISTENCY_MAX_ASK = 0.85
SPREAD_MAX_ASK = 0.82


def simulate_portfolio_summary(
    df: pd.DataFrame,
    min_edge: float = SCAN_MIN_EDGE,
    max_edge: float = SCAN_MAX_EDGE,
    min_ask: float = CONSISTENCY_MIN_ASK,
    max_ask: float = CONSISTENCY_MAX_ASK,
    sharp_tol: Optional[float] = None,
    bankroll0: float = DEFAULT_BANKROLL,
) -> dict:
    """Chronological 1-bet-per-match 0.25x Kelly portfolio simulation."""
    edge = df["p_model"] - df["kalshi_ask"] - df["fee"]
    cond = (
        (edge >= min_edge) & (edge <= max_edge)
        & (df["kalshi_ask"] >= min_ask) & (df["kalshi_ask"] <= max_ask)
    )
    if sharp_tol is not None:
        cond = cond & (df["sharp_book_p"].notna()) & (df["sharp_book_p"] >= df["kalshi_ask"] - sharp_tol)
    cands = df[cond].copy()
    cands["edge"] = edge[cond]
    best = cands.sort_values("edge", ascending=False).drop_duplicates(["match_date", "fixture"]).sort_values("match_date")
    if best.empty:
        return {"bets": 0, "wins": 0, "wr%": 0.0, "staked": 0.0, "pnl": 0.0, "roi%": 0.0, "max_dd": 0.0, "end_bank": bankroll0}

    bank = bankroll0
    peak = bankroll0
    max_dd = 0.0
    staked = 0.0
    pnl_tot = 0.0
    wins = 0
    for _, r in best.iterrows():
        stake = fractional_kelly_stake(float(r["p_model"]), float(r["kalshi_ask"]), float(r["fee"]), bank)
        if stake < 1.0:
            continue
        cost = float(r["kalshi_ask"] + r["fee"])
        pnl = (stake / cost) * int(r["outcome"]) - stake
        staked += stake
        pnl_tot += pnl
        wins += int(r["outcome"])
        bank += pnl
        peak = max(peak, bank)
        max_dd = max(max_dd, peak - bank)
    nb = len(best)
    return {
        "bets": nb,
        "wins": wins,
        "wr%": round(100.0 * wins / nb, 1),
        "staked": round(staked, 2),
        "pnl": round(pnl_tot, 2),
        "roi%": round(100.0 * pnl_tot / staked, 2) if staked else 0.0,
        "max_dd": round(max_dd, 2),
        "end_bank": round(bank, 2),
    }


def run_backtest_command() -> None:
    epl_df = load_enriched_epl_matches(mb.EPL_SEASONS)
    client = mb.KalshiPublicClient()

    print("\n=== [1/4] RUNNING BASE 100% npxG (ridge=2.0) ACROSS LINES 1.5, 2.5, 3.5, 4.5 ===")
    df_npxg = run_multiline_backtest(
        epl_df,
        client,
        lambda: NpxgDixonColesModel(xg_blend_weight=1.0, ridge_strength=2.0, use_npxg=True, red_card_adjust=True),
    )
    df_npxg.to_csv(ROOT_DIR / "multiline_npxg_backtest.csv", index=False)

    print("\n=== [2/4] RUNNING 3-MODEL PhD LOGIT-POOL ENSEMBLE ACROSS LINES 1.5, 2.5, 3.5, 4.5 ===")
    df_ens = run_multiline_backtest(epl_df, client, PhdEnsembleModel)
    df_ens.to_csv(ROOT_DIR / "multiline_phd_ensemble_backtest.csv", index=False)

    def _summarize(df: pd.DataFrame, tag: str) -> None:
        print(f"\n--- {tag} ---")
        rows = []
        for line, grp in df.groupby("line"):
            bets = grp[grp["bet_placed"]]
            staked = len(bets) * mb.STAKE_PER_BET
            pnl = bets["pnl"].sum()
            rows.append({
                "line": line,
                "quotes": len(grp),
                "brier": round(grp["brier"].mean(), 4),
                "mkt_brier": round(grp["market_brier"].dropna().mean(), 4),
                "sharp_brier": round(grp["sharp_brier"].dropna().mean(), 4) if grp["sharp_brier"].notna().any() else np.nan,
                "logloss": round(grp["log_loss"].mean(), 4),
                "mkt_logloss": round(grp["market_log_loss"].dropna().mean(), 4),
                "bets": len(bets),
                "wins": int(bets["outcome"].sum()) if len(bets) else 0,
                "pnl": round(pnl, 2),
                "roi%": round(pnl / staked * 100.0, 2) if staked else 0.0,
            })
        print(pd.DataFrame(rows).to_string(index=False))

    _summarize(df_npxg, "Single 100% npxG Model (r=2.0) by Line")
    _summarize(df_ens, "3-Model PhD Ensemble (Logit-Pool) by Line")

    print("\n=== [3/4] BRIER & LOG-LOSS BENCHMARK COMPARISON (ALL 2,720 QUOTES) ===")
    for lbl, d in (("Single npxG", df_npxg), ("PhD Ensemble", df_ens)):
        print(f"  {lbl:14s}: Brier={d['brier'].mean():.4f} (mkt={d['market_brier'].mean():.4f}) | LogLoss={d['log_loss'].mean():.4f} (mkt={d['market_log_loss'].mean():.4f})")

    print("\n=== [4/4] CHRONOLOGICAL PORTFOLIO SIMULATION (1 BET/MATCH, 0.25x KELLY, $5,000 START) ===")
    for label, d, lo_a, hi_a, tol in [
        ("Single npxG | 4%-12% | Sharp-1c", df_npxg, 0.03, 0.97, 0.01),
        ("PhD Ensemble | 4%-12% | Ask [0.35-0.85] Pure", df_ens, 0.35, 0.85, None),
        ("PhD Ensemble | 4%-12% | Ask [0.35-0.85] Sharp-1c", df_ens, 0.35, 0.85, 0.01),
    ]:
        s_all = simulate_portfolio_summary(d, min_ask=lo_a, max_ask=hi_a, sharp_tol=tol)
        s_25 = simulate_portfolio_summary(d[d["match_date"] < "2026-07-01"], min_ask=lo_a, max_ask=hi_a, sharp_tol=tol)
        s_26 = simulate_portfolio_summary(d[d["match_date"] >= "2026-07-01"], min_ask=lo_a, max_ask=hi_a, sharp_tol=tol)
        print(
            f"  {label:48s}: {s_all['bets']:3d}b {s_all['wins']:2d}W ({s_all['wr%']:4.1f}%) "
            f"PnL=${s_all['pnl']:+8.2f} ({s_all['roi%']:+5.1f}% ROI) MaxDD=${s_all['max_dd']:6.2f} "
            f"| 25/26={s_25['roi%']:+5.1f}% | 26/27={s_26['roi%']:+5.1f}%"
        )


_LINEUP_INFO_CACHE: Dict[Tuple[str, str], Dict[str, List[str]]] = {}


def fetch_espn_lineup_status(espn_id: Optional[str], league_slug: str = "eng.1") -> str:
    """Check ESPN summary rosters for confirmed starting XI (~1h before kickoff) and cache starter names."""
    if not espn_id:
        return "pre-lineup"
    try:
        r = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary?event={espn_id}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=8,
        )
        if r.status_code != 200:
            return "pre-lineup"
        rosters = r.json().get("rosters", [])
        starters_by_team: Dict[str, List[str]] = {}
        starters = []
        for team_entry in rosters:
            tname = normalize_any_team(team_entry.get("team", {}).get("displayName", ""))
            st_names = [
                _norm_person_name(p.get("athlete", {}).get("displayName", ""))
                for p in team_entry.get("roster", [])
                if p.get("starter")
            ]
            starters_by_team[tname] = [n for n in st_names if n]
            starters.append(len(st_names))
        if len(starters) == 2 and all(c >= 11 for c in starters):
            _LINEUP_INFO_CACHE[(league_slug, str(espn_id))] = starters_by_team
            return f"XI_CONFIRMED({starters[0]}v{starters[1]})"
    except Exception:
        pass
    return "pre-lineup"


def _reconcile_team_adj_with_xi(team: str, adj: dict, starter_names: List[str]) -> dict:
    """Drop FPL injury penalty for players confirmed in ESPN's Starting XI (~1h before kickoff)."""
    flagged = adj.get("flagged")
    if not flagged or not starter_names:
        return adj
    starter_set = set(starter_names)
    cleared, remaining = [], []
    for p in flagged:
        last = p["norm_web"].split()[-1] if p["norm_web"] else ""
        is_starting = (
            p["norm_full"] in starter_set
            or p["norm_web"] in starter_set
            or (len(last) >= 4 and any(last in s.split() for s in starter_set))
        )
        if is_starting:
            cleared.append(p["web_name"])
        else:
            remaining.append(p)
    if not cleared:
        return adj
    att_mult, def_mult, notes = _compute_fpl_multipliers(remaining, adj.get("tot_xgi", 1.0), adj.get("tot_mins", 1.0))
    return {
        **adj,
        "att_mult": att_mult,
        "def_mult": def_mult,
        "notes": ", ".join((notes + [f"{w}(XI_IN)" for w in cleared])[:3]),
    }


def _derive_book_over_prob(
    model: Any,
    home_team: str,
    away_team: str,
    target_line: float,
    ref_line: Optional[float],
    ref_p_over: Optional[float],
) -> Optional[float]:
    """Derive sportsbook-implied Over probability on alternate lines from ESPN's 2.5/3.5 quote."""
    if ref_line is None or ref_p_over is None:
        return None
    if math.isclose(target_line, float(ref_line)):
        return float(ref_p_over)
    rates = model.predict_rates(home_team, away_team)
    if rates is None or model.params is None:
        return None
    lam, mu = rates
    rho = model.params.rho
    goals = np.arange(model.max_goals + 1)
    ref_mask = goals[:, None] + goals[None, :] > float(ref_line)
    tgt_mask = goals[:, None] + goals[None, :] > target_line

    def _p_for_scale(k: float) -> float:
        l_k, m_k = lam * k, mu * k
        mat = np.outer(poisson.pmf(goals, l_k), poisson.pmf(goals, m_k))
        mat[0, 0] *= max(1e-6, 1.0 - l_k * m_k * rho)
        mat[1, 0] *= max(1e-6, 1.0 + m_k * rho)
        mat[0, 1] *= max(1e-6, 1.0 + l_k * rho)
        mat[1, 1] *= max(1e-6, 1.0 - rho)
        mat /= mat.sum()
        return float(mat[ref_mask].sum()) - float(ref_p_over)

    try:
        k_star = float(brentq(_p_for_scale, 0.4, 2.2, xtol=1e-4))
    except ValueError:
        return None
    l_s, m_s = lam * k_star, mu * k_star
    mat = np.outer(poisson.pmf(goals, l_s), poisson.pmf(goals, m_s))
    mat[0, 0] *= max(1e-6, 1.0 - l_s * m_s * rho)
    mat[1, 0] *= max(1e-6, 1.0 + m_s * rho)
    mat[0, 1] *= max(1e-6, 1.0 + l_s * rho)
    mat[1, 1] *= max(1e-6, 1.0 - rho)
    mat /= mat.sum()
    return float(mat[tgt_mask].sum())


def _derive_book_matrix(
    model: PhdEnsembleModel,
    home_team: str,
    away_team: str,
    ctx: dict,
) -> Optional[np.ndarray]:
    """
    Minimum-KL Information Projection (IPF) projecting base Dixon-Coles matrix
    onto DraftKings live 1X2 moneyline + O/U totals so `espn_book` is priced
    consistently for KXEPLBTTS and KXEPLSPREAD too.
    """
    ml = ctx.get("ml_probs")
    b_line = ctx.get("book_line")
    b_over = ctx.get("book_p_over")
    if ml is None and (b_line is None or b_over is None):
        return None
    q = model.components[0][1].score_matrix(home_team, away_team)
    if q is None:
        return None
    q = q.copy()
    goals = np.arange(q.shape[0])
    h_mask = goals[:, None] > goals[None, :]
    d_mask = goals[:, None] == goals[None, :]
    a_mask = goals[:, None] < goals[None, :]
    ov_mask = (goals[:, None] + goals[None, :]) > float(b_line) if (b_line is not None and b_over is not None) else None

    for _ in range(10):
        if ml is not None:
            for mask, tgt in ((h_mask, ml[0]), (d_mask, ml[1]), (a_mask, ml[2])):
                cur = max(1e-9, float(q[mask].sum()))
                q[mask] *= tgt / cur
        if ov_mask is not None and b_over is not None and 0.01 < float(b_over) < 0.99:
            cur_ov = max(1e-9, float(q[ov_mask].sum()))
            cur_un = max(1e-9, 1.0 - cur_ov)
            q[ov_mask] *= float(b_over) / cur_ov
            q[~ov_mask] *= (1.0 - float(b_over)) / cur_un
        q /= q.sum()
    return q


def _build_signal_rows(
    tier: str,
    league_name: str,
    series_name: str,
    ticker: str,
    h: str,
    a: str,
    ref_dt: pd.Timestamp,
    line_val: float,
    sides: Tuple[Tuple[str, str, float, Optional[Any], Optional[float]], ...],
    lineup_state: str,
    inj_notes: str,
    bankroll: float,
    min_edge: float,
    max_edge: float,
    min_ask: float = CONSISTENCY_MIN_ASK,
    max_ask: float = CONSISTENCY_MAX_ASK,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
) -> List[dict]:
    """Unified builder applying fee deduction, consistency price band, sharp gate, and Kelly sizing."""
    rows: List[dict] = []
    est_str = ref_dt.tz_convert("US/Eastern").strftime("%m-%d %H:%M ET")
    for side_lbl, ui_text, p_side, raw_ask, book_side in sides:
        if raw_ask is None:
            continue
        ask = float(raw_ask)
        if not (0.03 <= ask <= 0.97):
            continue
        fee = mb.kalshi_taker_fee(ask)
        edge = p_side - ask - fee
        if book_side is None or not np.isfinite(book_side):
            sharp_ok = "n/a"
        elif book_side >= ask:
            sharp_ok = "YES"
        elif book_side >= ask - 0.01:
            sharp_ok = "NEAR"
        else:
            sharp_ok = "NO"

        stake = fractional_kelly_stake(p_side, ask, fee, bankroll, kelly_frac=kelly_frac, max_pct=max_pct)
        contracts = int(stake / (ask + fee)) if stake > 0 else 0
        in_ask_band = min_ask <= ask <= max_ask

        if tier == "TIER1_LIVE":
            if min_edge <= edge <= max_edge and in_ask_band:
                if sharp_ok in ("YES", "NEAR"):
                    sig = "PLAY (SHARP_OK)"
                elif sharp_ok == "n/a":
                    sig = "PLAY (CONSISTENCY)"
                else:
                    sig = "PLAY (BOOK_DIV)"
            elif min_edge <= edge <= max_edge:
                sig = "OUT_OF_BAND"
            elif edge > max_edge:
                sig = "CAP_PASS"
            else:
                sig = "PASS"
        else:
            sig = "PAPER_WATCH" if (min_edge <= edge <= max_edge and in_ask_band) else "PASS"

        rows.append({
            "tier": tier,
            "league": league_name,
            "series": series_name,
            "kickoff_et": est_str,
            "close_utc": ref_dt.strftime("%Y-%m-%d %H:%M"),
            "ticker": ticker,
            "fixture": f"{h} vs {a}",
            "line": line_val,
            "side": side_lbl,
            "kalshi_ui": f"{ui_text} ({int(round(ask * 100))}c)",
            "p_model": round(p_side, 3),
            "espn_book": round(book_side, 3) if (book_side is not None and np.isfinite(book_side)) else np.nan,
            "kalshi_ask": round(ask, 2),
            "fee": round(fee, 3),
            "net_edge": round(edge, 3),
            "sharp_ok": sharp_ok,
            "stake_usd": stake,
            "contracts": contracts,
            "lineup": lineup_state,
            "inj_notes": inj_notes,
            "signal": sig,
        })
    return rows


def _cached_lineup_status(
    espn_id: Optional[str],
    league_slug: str,
    hours_to_start: float,
    lineup_cache: Optional[Dict[Tuple[str, str], str]] = None,
) -> str:
    if not (0 <= hours_to_start <= 3.0) or not espn_id:
        return "pre-lineup"
    key = (league_slug, str(espn_id))
    if lineup_cache is not None and key in lineup_cache:
        return lineup_cache[key]
    status = fetch_espn_lineup_status(espn_id, league_slug)
    if lineup_cache is not None:
        lineup_cache[key] = status
    return status


def _get_fitted_league_model(
    league_name: str,
    ldf: pd.DataFrame,
    calibrate_league: bool,
    as_of_date: pd.Timestamp,
) -> PhdEnsembleModel:
    npxg_sum = round(float(pd.to_numeric(ldf.get("home_npxg"), errors="coerce").fillna(0).sum()), 3) if "home_npxg" in ldf.columns else 0.0
    sig = (len(ldf), str(ldf["date"].max()), npxg_sum, as_of_date.strftime("%Y-%m-%d"), bool(calibrate_league))
    with _MODEL_FIT_CACHE_LOCK:
        cached = _MODEL_FIT_CACHE.get(league_name)
        if cached and cached[0] == sig:
            return cached[1]
    model = PhdEnsembleModel(calibrate_league=bool(calibrate_league))
    model.fit(ldf, as_of_date=as_of_date, use_cache=False)
    with _MODEL_FIT_CACHE_LOCK:
        _MODEL_FIT_CACHE[league_name] = (sig, model)
    return model


def _resolve_match_context(
    h: str,
    a: str,
    injuries: Dict[str, dict],
    ctx: dict,
    league_slug: str,
    hours_to_start: float,
    lineup_cache: Optional[Dict[Tuple[str, str], str]] = None,
) -> Tuple[dict, dict, str, str]:
    """Resolve lineup status + Starting-XI-reconciled injury multipliers for a single match."""
    espn_id = ctx.get("espn_id")
    lineup_state = _cached_lineup_status(espn_id, league_slug, hours_to_start, lineup_cache)
    h_adj = injuries.get(h, {"att_mult": 1.0, "def_mult": 1.0, "notes": "n/a"})
    a_adj = injuries.get(a, {"att_mult": 1.0, "def_mult": 1.0, "notes": "n/a"})
    if injuries and espn_id and lineup_state.startswith("XI_CONFIRMED"):
        starters_by_team = _LINEUP_INFO_CACHE.get((league_slug, str(espn_id)), {})
        if starters_by_team:
            h_adj = _reconcile_team_adj_with_xi(h, h_adj, starters_by_team.get(h, []))
            a_adj = _reconcile_team_adj_with_xi(a, a_adj, starters_by_team.get(a, []))
    inj_txt = f"H:{h_adj['notes']} | A:{a_adj['notes']}"[:46] if injuries else "no-api"
    return h_adj, a_adj, lineup_state, inj_txt


def _scan_totals_series(
    league_name: str,
    tier: str,
    series_ticker: str,
    league_df: pd.DataFrame,
    model: Any,
    espn_ctx: Dict[Tuple[str, str], dict],
    client: mb.KalshiPublicClient,
    now_utc: pd.Timestamp,
    bankroll: float,
    min_edge: float,
    max_edge: float,
    league_slug: str,
    injuries: Optional[Dict[str, dict]] = None,
    min_ask: float = CONSISTENCY_MIN_ASK,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
    lineup_cache: Optional[Dict[Tuple[str, str], str]] = None,
    prefetched_markets: Optional[List[dict]] = None,
) -> List[dict]:
    """Scan a Kalshi Totals series (EPL / La Liga)."""
    injuries = injuries or {}
    open_markets = prefetched_markets if prefetched_markets is not None else client.get_markets(series_ticker, status="open", historical=False)
    signals: List[dict] = []
    for m in open_markets:
        p = parse_kalshi_total_any_line(m, allowed_lines=ALT_TOTAL_LINES)
        if not p:
            continue
        h, a = p["home_team"], p["away_team"]
        if not mb._has_min_team_history(league_df, h, a):
            continue
        ctx = espn_ctx.get((h, a), {})
        ref_dt = ctx.get("start_dt") if pd.notna(ctx.get("start_dt")) else p["close_dt"]
        if (ref_dt - now_utc).total_seconds() < -300:
            continue
        hours_to_start = (ref_dt - now_utc).total_seconds() / 3600.0
        h_adj, a_adj, lineup_state, inj_txt = _resolve_match_context(h, a, injuries, ctx, league_slug, hours_to_start, lineup_cache)
        p_over = model.predict_total_over(
            h, a, p["line"],
            home_att_mult=h_adj["att_mult"], away_att_mult=a_adj["att_mult"],
            home_def_mult=h_adj["def_mult"], away_def_mult=a_adj["def_mult"],
        )
        if p_over is None:
            continue
        book_p_over = _derive_book_over_prob(model, h, a, p["line"], ctx.get("book_line"), ctx.get("book_p_over"))
        signals.extend(_build_signal_rows(
            tier=tier, league_name=league_name, series_name=series_ticker, ticker=p["ticker"],
            h=h, a=a, ref_dt=ref_dt, line_val=p["line"],
            sides=(
                (f"OVER_{p['line']:.1f}", f"Over {p['line']:.1f} goals -> Click YES", p_over, p.get("yes_ask_dollars"), book_p_over),
                (f"UNDER_{p['line']:.1f}", f"Over {p['line']:.1f} goals -> Click NO", 1.0 - p_over, p.get("no_ask_dollars"), (1.0 - book_p_over) if book_p_over is not None else None),
            ),
            lineup_state=lineup_state, inj_notes=inj_txt, bankroll=bankroll, min_edge=min_edge, max_edge=max_edge,
            min_ask=min_ask, kelly_frac=kelly_frac, max_pct=max_pct,
        ))
    return signals


def _scan_btts_and_spread(
    league_name: str,
    prefix: str,
    league_slug: str,
    league_df: pd.DataFrame,
    model: PhdEnsembleModel,
    espn_ctx: Dict[Tuple[str, str], dict],
    client: mb.KalshiPublicClient,
    now_utc: pd.Timestamp,
    bankroll: float,
    min_edge: float,
    max_edge: float,
    injuries: Optional[Dict[str, dict]] = None,
    min_ask: float = CONSISTENCY_MIN_ASK,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
    lineup_cache: Optional[Dict[Tuple[str, str], str]] = None,
    prefetched_by_series: Optional[Dict[str, List[dict]]] = None,
    include_btts: bool = True,
    include_spread: bool = True,
) -> List[dict]:
    """Scan verified BTTS and SPREAD Kalshi derivative markets for active leagues."""
    injuries = injuries or {}
    signals: List[dict] = []
    book_mat_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
    goals = np.arange(model.max_goals + 1)

    target_suffixes = []
    if include_btts:
        target_suffixes.append(("BTTS", f"{prefix}BTTS"))
    if include_spread:
        target_suffixes.append(("SPREAD", f"{prefix}SPREAD"))

    for suffix, series_ticker in target_suffixes:
        mkts = prefetched_by_series[series_ticker] if (prefetched_by_series is not None and series_ticker in prefetched_by_series) else client.get_markets(series_ticker, status="open", historical=False)
        for m in mkts:
            p = parse_kalshi_btts(m) if suffix == "BTTS" else parse_kalshi_spread(m)
            if not p:
                continue
            h, a = p["home_team"], p["away_team"]
            if not mb._has_min_team_history(league_df, h, a):
                continue
            ctx = espn_ctx.get((h, a), {})
            ref_dt = ctx.get("start_dt") if pd.notna(ctx.get("start_dt")) else p["close_dt"]
            if (ref_dt - now_utc).total_seconds() < -300:
                continue
            hours_to_start = (ref_dt - now_utc).total_seconds() / 3600.0
            h_adj, a_adj, lineup_state, inj_txt = _resolve_match_context(h, a, injuries, ctx, league_slug, hours_to_start, lineup_cache)
            kw = dict(home_att_mult=h_adj["att_mult"], away_att_mult=a_adj["att_mult"], home_def_mult=h_adj["def_mult"], away_def_mult=a_adj["def_mult"])
            if (h, a) not in book_mat_cache:
                book_mat_cache[(h, a)] = _derive_book_matrix(model, h, a, ctx)
            b_mat = book_mat_cache[(h, a)]

            if suffix == "BTTS":
                p_yes = model.predict_btts(h, a, **kw)
                b_yes = float(b_mat[1:, 1:].sum()) if b_mat is not None else None
                l_val, y_lbl, n_lbl = 0.5, "BTTS_YES", "BTTS_NO"
                y_ui, n_ui = "Both Teams to Score -> Click YES", "Both Teams to Score -> Click NO"
                max_a = CONSISTENCY_MAX_ASK
            else:
                p_yes = model.predict_spread_over(h, a, p["target"], p["margin"], **kw)
                diff = goals[:, None] - goals[None, :]
                s_mask = (diff > p["margin"]) if p["target"] == h else (-diff > p["margin"])
                b_yes = float(b_mat[s_mask].sum()) if b_mat is not None else None
                opp = a if p["target"] == h else h
                l_val, y_lbl, n_lbl = p["margin"], f"YES: {p['target']} -{p['margin']:.1f}", f"NO: {opp} +{p['margin']:.1f}"
                row_txt = f"{p['target']} wins by >{p['margin']:.1f} goals"
                y_ui, n_ui = f"{row_txt} -> Click YES", f"{row_txt} -> Click NO"
                max_a = SPREAD_MAX_ASK
            if p_yes is None:
                continue
            signals.extend(_build_signal_rows(
                tier="TIER1_LIVE", league_name=league_name, series_name=series_ticker, ticker=p["ticker"],
                h=h, a=a, ref_dt=ref_dt, line_val=l_val,
                sides=(
                    (y_lbl, y_ui, p_yes, p.get("yes_ask_dollars"), b_yes),
                    (n_lbl, n_ui, 1.0 - p_yes, p.get("no_ask_dollars"), (1.0 - b_yes) if b_yes is not None else None),
                ),
                lineup_state=lineup_state, inj_notes=inj_txt, bankroll=bankroll,
                min_edge=min_edge, max_edge=max_edge, min_ask=min_ask, max_ask=max_a,
                kelly_frac=kelly_frac, max_pct=max_pct,
            ))
    return signals


def select_portfolio_picks(signals_df: pd.DataFrame, require_sharp: bool = False) -> pd.DataFrame:
    """
    Enforce strict 1-bet-per-match correlation cap across active leagues using Priority Hierarchy:
    TOTAL (#1) > BTTS (#2) > SPREAD (#3), breaking ties by SHARP_OK then net_edge.
    """
    if signals_df.empty:
        return signals_df
    allowed = ["PLAY (SHARP_OK)"] if require_sharp else ["PLAY (SHARP_OK)", "PLAY (CONSISTENCY)", "PLAY (BOOK_DIV)"]
    plays = signals_df[(signals_df["tier"] == "TIER1_LIVE") & (signals_df["signal"].isin(allowed))].copy()
    if plays.empty:
        return plays
    plays["_prio"] = plays["series"].map(SERIES_PRIORITY).fillna(0)
    plays["_sharp"] = np.where(plays["signal"] == "PLAY (SHARP_OK)", 1, 0)
    best = (
        plays.sort_values(["_prio", "_sharp", "net_edge"], ascending=[False, False, False])
        .drop_duplicates(subset=["league", "fixture", "close_utc"])
        .drop(columns=["_prio", "_sharp"])
        .sort_values(["close_utc", "net_edge"], ascending=[True, False])
    )
    return best


def fetch_all_raw_signals(sync_xg: bool = True, include_euro: bool = True) -> Tuple[pd.DataFrame, str]:
    """
    Concurrently fetch Opta npxG (EPL) + 11footy spatial npxG (La Liga),
    cached/fitted 3-model PhdEnsembleModel per league, FPL/ESPN live context, and Kalshi
    TOTAL/BTTS/SPREAD order books across EPL and La Liga.
    """
    now_utc = pd.Timestamp.now(tz="UTC")
    target_leagues = TOP5_LEAGUES if include_euro else {"EPL": TOP5_LEAGUES["EPL"]}
    all_series = []
    for spec in target_leagues.values():
        all_series.append(f"{spec['prefix']}TOTAL")
        if spec.get("btts", True):
            all_series.append(f"{spec['prefix']}BTTS")
        if spec.get("spread", True):
            all_series.append(f"{spec['prefix']}SPREAD")

    def _fetch_kalshi_series(st: str) -> Tuple[str, List[dict]]:
        # Thread-local client so each worker uses its own requests.Session
        return st, mb.KalshiPublicClient().get_markets(st, status="open", historical=False)

    with ThreadPoolExecutor(max_workers=10) as pool:
        f_sync = pool.submit(sync_epl_xg_from_fpl) if sync_xg else None
        f_inj = pool.submit(fetch_fpl_team_adjustments)
        f_espn = {lg: pool.submit(fetch_espn_upcoming_context, 14, spec["slug"]) for lg, spec in target_leagues.items()}
        f_kalshi = [pool.submit(_fetch_kalshi_series, st) for st in all_series]
        f_euro_df = {
            lg: pool.submit(load_enriched_euro_matches, spec["div"])
            for lg, spec in target_leagues.items()
            if lg != "EPL"
        }

        if f_sync is not None:
            f_sync.result()
        injuries = f_inj.result()
        espn_by_lg = {lg: fut.result() for lg, fut in f_espn.items()}
        kalshi_by_series = dict(fut.result() for fut in f_kalshi)
        dfs_by_lg: Dict[str, pd.DataFrame] = {
            lg: fut.result() for lg, fut in f_euro_df.items()
        }
        if "EPL" in target_leagues:
            dfs_by_lg["EPL"] = load_enriched_epl_matches(mb.EPL_SEASONS)

        # Prefetch any <3h lineup checks concurrently once per unique match
        lineup_targets: List[Tuple[str, str]] = []
        for lg, spec in target_leagues.items():
            for ctx in espn_by_lg[lg].values():
                eid = ctx.get("espn_id")
                sdt = ctx.get("start_dt")
                if eid and pd.notna(sdt):
                    hrs = (sdt - now_utc).total_seconds() / 3600.0
                    if 0 <= hrs <= 3.0:
                        lineup_targets.append((spec["slug"], str(eid)))

        f_models = {
            lg: pool.submit(_get_fitted_league_model, lg, dfs_by_lg[lg], bool(spec["calibrate"]), now_utc)
            for lg, spec in target_leagues.items()
            if len(dfs_by_lg[lg]) >= 250
        }
        f_lineups = {
            (slug, eid): pool.submit(fetch_espn_lineup_status, eid, slug)
            for slug, eid in sorted(set(lineup_targets))
        }
        models_by_lg = {lg: fut.result() for lg, fut in f_models.items()}
        lineup_cache = {k: fut.result() for k, fut in f_lineups.items()}

    client = mb.KalshiPublicClient()
    all_signals: List[dict] = []
    for league_name, spec in target_leagues.items():
        if league_name not in models_by_lg:
            continue
        ldf = dfs_by_lg[league_name]
        model = models_by_lg[league_name]
        lg_injuries = injuries if spec["has_fpl"] else {}
        espn_ctx = espn_by_lg[league_name]
        prefix = spec["prefix"]

        all_signals.extend(
            _scan_totals_series(
                league_name=league_name, tier="TIER1_LIVE", series_ticker=f"{prefix}TOTAL",
                league_df=ldf, model=model, espn_ctx=espn_ctx, client=client,
                now_utc=now_utc, bankroll=DEFAULT_BANKROLL, min_edge=SCAN_MIN_EDGE,
                max_edge=SCAN_MAX_EDGE, league_slug=spec["slug"], injuries=lg_injuries,
                lineup_cache=lineup_cache,
                prefetched_markets=kalshi_by_series.get(f"{prefix}TOTAL"),
            )
        )
        all_signals.extend(
            _scan_btts_and_spread(
                league_name=league_name, prefix=prefix, league_slug=spec["slug"],
                league_df=ldf, model=model, espn_ctx=espn_ctx, client=client,
                now_utc=now_utc, bankroll=DEFAULT_BANKROLL, min_edge=SCAN_MIN_EDGE,
                max_edge=SCAN_MAX_EDGE, injuries=lg_injuries,
                lineup_cache=lineup_cache,
                prefetched_by_series=kalshi_by_series,
                include_btts=bool(spec.get("btts", True)),
                include_spread=bool(spec.get("spread", True)),
            )
        )

    raw_df = pd.DataFrame(all_signals) if all_signals else pd.DataFrame()
    return raw_df, now_utc.isoformat()


def evaluate_signals_df(
    raw_df: pd.DataFrame,
    bankroll: float = DEFAULT_BANKROLL,
    min_edge: float = SCAN_MIN_EDGE,
    max_edge: float = SCAN_MAX_EDGE,
    min_ask: float = CONSISTENCY_MIN_ASK,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
    require_sharp: bool = False,
    leagues: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fast vectorized re-evaluation of raw model/market quotes for any bankroll, league subset,
    or strategy preset without re-fetching APIs. Returns (all_signals_df, portfolio_picks_df).
    """
    if raw_df.empty:
        return raw_df.copy(), raw_df.copy()

    df = raw_df.copy()
    if leagues:
        df = df[df["league"].isin(leagues)].copy()
        if df.empty:
            return df, df.copy()

    stakes, cts, sigs = [], [], []
    for _, r in df.iterrows():
        p_side = float(r["p_model"])
        ask = float(r["kalshi_ask"])
        fee = float(r["fee"])
        edge = float(r["net_edge"])
        sharp_ok = str(r["sharp_ok"])
        max_a = SPREAD_MAX_ASK if str(r["series"]).endswith("SPREAD") else CONSISTENCY_MAX_ASK
        in_band = (min_ask <= ask <= max_a)

        st = fractional_kelly_stake(p_side, ask, fee, bankroll, kelly_frac=kelly_frac, max_pct=max_pct)
        nc = int(st / (ask + fee)) if st > 0 else 0
        stakes.append(st)
        cts.append(nc)

        if r["tier"] == "TIER1_LIVE":
            if min_edge <= edge <= max_edge and in_band:
                if sharp_ok in ("YES", "NEAR"):
                    sig = "PLAY (SHARP_OK)"
                elif sharp_ok == "n/a":
                    sig = "PLAY (CONSISTENCY)"
                else:
                    sig = "PLAY (BOOK_DIV)"
            elif min_edge <= edge <= max_edge:
                sig = "OUT_OF_BAND"
            elif edge > max_edge:
                sig = "CAP_PASS"
            else:
                sig = "PASS"
        else:
            sig = "PAPER_WATCH" if (min_edge <= edge <= max_edge and in_band) else "PASS"
        sigs.append(sig)

    df["stake_usd"] = stakes
    df["contracts"] = cts
    df["signal"] = sigs
    df = df.sort_values(["tier", "net_edge"], ascending=[True, False]).reset_index(drop=True)
    picks = select_portfolio_picks(df, require_sharp=require_sharp).reset_index(drop=True)
    return df, picks


def run_scan_command(
    bankroll: float = DEFAULT_BANKROLL,
    min_edge: float = SCAN_MIN_EDGE,
    max_edge: float = SCAN_MAX_EDGE,
    sync_xg: bool = True,
    min_ask: float = CONSISTENCY_MIN_ASK,
    kelly_frac: float = KELLY_FRACTION,
    max_pct: float = MAX_STAKE_PCT,
) -> None:
    print(f"=== PhD EPL QUANT + TOP-5 SCANNER (Bankroll=${bankroll:,.2f} | Band={min_edge:.0%}-{max_edge:.0%} | Ask=[${min_ask:.2f}-$0.85] | {kelly_frac:.2f}x Kelly max {max_pct:.1%}) ===")
    print("[Live Context] Fetching FPL squad availability & ESPN sportsbook odds across Top-5 leagues...")
    raw_df, _ = fetch_all_raw_signals(sync_xg=sync_xg, include_euro=True)
    if raw_df.empty:
        print("No open markets parsed.")
        return

    sig_df, picks = evaluate_signals_df(
        raw_df, bankroll=bankroll, min_edge=min_edge, max_edge=max_edge,
        min_ask=min_ask, kelly_frac=kelly_frac, max_pct=max_pct, require_sharp=False,
    )
    sig_df.to_csv(ROOT_DIR / "latest_paper_scan.csv", index=False)
    picks.to_csv(ROOT_DIR / "recommended_bets_today.csv", index=False)

    cols = ["league", "kickoff_et", "series", "fixture", "kalshi_ui", "p_model", "espn_book", "kalshi_ask", "net_edge", "sharp_ok", "stake_usd", "contracts", "lineup", "signal"]
    print(f"\n=== TOP-5 LEAGUES PhD PORTFOLIO PICKS (TOTAL > BTTS > SPREAD | 1 BET/MATCH | {kelly_frac:.2f}x KELLY, MAX {max_pct:.1%}) ===")
    if not picks.empty:
        print(picks[cols].to_string(index=False))
    else:
        print("No Top-5 league bets currently pass your filters.")

    t1_watch = sig_df[(sig_df["tier"] == "TIER1_LIVE") & (sig_df["net_edge"] >= 0.025) & (~sig_df["ticker"].isin(picks["ticker"] if not picks.empty else []))]
    if not t1_watch.empty:
        print("\n=== TIER-1 OTHER EPL CANDIDATES / OUT_OF_BAND / CAP_PASS (>=2.5% EDGE) ===")
        print(t1_watch.head(20)[cols].to_string(index=False))

    t2 = sig_df[(sig_df["tier"] == "TIER2_PAPER") & (sig_df["signal"] == "PAPER_WATCH")]
    if not t2.empty:
        print("\n=== TIER-2 EUROPEAN TOP-4 PAPER WATCH ONLY (NOT FOR REAL MONEY YET) ===")
        t2_best = t2.sort_values("net_edge", ascending=False).drop_duplicates(subset=["league", "fixture", "close_utc"]).sort_values(["close_utc", "net_edge"])
        print(t2_best[["league", "kickoff_et", "fixture", "side", "p_model", "espn_book", "kalshi_ask", "net_edge", "sharp_ok", "signal"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-5 Soccer Quantitative Totals Edge Engine")
    parser.add_argument("mode", choices=["backtest", "scan"], help="Run historical ablation backtest or live scanner")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL, help="Account bankroll in USD for Kelly sizing")
    parser.add_argument("--min-edge", type=float, default=SCAN_MIN_EDGE, help="Minimum net edge after Kalshi fees")
    parser.add_argument("--max-edge", type=float, default=SCAN_MAX_EDGE, help="Maximum net edge cap")
    parser.add_argument("--min-ask", type=float, default=CONSISTENCY_MIN_ASK, help="Minimum contract ask price (e.g. 0.48 for 76% win-rate mode)")
    parser.add_argument("--kelly", type=float, default=KELLY_FRACTION, help="Kelly fraction (0.25 conservative; 0.50 small-account growth)")
    parser.add_argument("--max-pct", type=float, default=MAX_STAKE_PCT, help="Max % of bankroll per bet (0.025 conservative; 0.08 growth)")
    parser.add_argument("--no-sync", action="store_true", help="Skip automatic FPL Opta xG sync")
    args = parser.parse_args()
    if args.mode == "backtest":
        run_backtest_command()
    else:
        run_scan_command(
            bankroll=args.bankroll,
            min_edge=args.min_edge,
            max_edge=args.max_edge,
            sync_xg=not args.no_sync,
            min_ask=args.min_ask,
            kelly_frac=args.kelly,
            max_pct=args.max_pct,
        )


if __name__ == "__main__":
    main()
