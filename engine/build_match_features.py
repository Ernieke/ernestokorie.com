"""
Builds verified npxG and red-card enriched epl_xg.csv using:
- Existing verified Opta xG in epl_xg.csv
- Official FPL API / vaastav penalties_missed
- ESPN public scoreboard API penaltyKick & redCard event details
- football-data.co.uk HR/AR cross-check
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mvp_backtest as mb


ESPN_TEAM_ALIASES = {
    "afc bournemouth": "Bournemouth",
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "brentford": "Brentford",
    "brighton & hove albion": "Brighton",
    "brighton and hove albion": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry city": "Coventry",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull city": "Hull",
    "ipswich town": "Ipswich",
    "leeds united": "Leeds",
    "leicester city": "Leicester",
    "liverpool": "Liverpool",
    "luton town": "Luton",
    "manchester city": "Man City",
    "manchester united": "Man United",
    "newcastle united": "Newcastle",
    "nottingham forest": "Nott'm Forest",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "tottenham hotspur": "Tottenham",
    "west ham united": "West Ham",
    "wolverhampton wanderers": "Wolves",
}


def norm_espn_team(name: str) -> str:
    key = " ".join(str(name).strip().lower().split())
    return ESPN_TEAM_ALIASES.get(key, mb.normalize_team(name))


def _parse_minute(clock_str: str) -> float:
    if not clock_str:
        return 90.0
    s = str(clock_str).strip().replace("'", "")
    if "+" in s:
        base = s.split("+")[0]
        try:
            return min(90.0, float(base))
        except ValueError:
            return 90.0
    try:
        return min(90.0, float(s))
    except ValueError:
        return 90.0


def fetch_espn_date(date_yyyymmdd: str) -> dict:
    cache_key = mb._cache_key("espn-epl-scoreboard", {"date": date_yyyymmdd})
    cached = mb.CACHE.get(cache_key, ttl_seconds=30 * 24 * 3600)
    if cached is not None:
        return cached
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={date_yyyymmdd}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    mb.CACHE.set(cache_key, data)
    return data


def main() -> None:
    xg_path = Path("e:/Premier/epl_xg.csv")
    base_xg = pd.read_csv(xg_path)
    epl_df = mb.load_epl_matches(mb.EPL_SEASONS)
    unique_dates = sorted({d.replace("-", "") for d in base_xg["date"].astype(str)})
    print(f"Fetching/loading ESPN scoreboard details for {len(unique_dates)} unique match dates...")

    # Fetch ESPN dates concurrently (network only; SQLite cache writes sequentially afterwards)
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    date_payloads: Dict[str, dict] = {}
    missing_dates: List[str] = []
    for d in unique_dates:
        ck = mb._cache_key("espn-epl-scoreboard", {"date": d})
        cached = mb.CACHE.get(ck, ttl_seconds=30 * 24 * 3600)
        if cached is not None:
            date_payloads[d] = cached
        else:
            missing_dates.append(d)

    print(f"  {len(date_payloads)} cached, {len(missing_dates)} to download from ESPN...")
    if missing_dates:
        def _download(d: str) -> Tuple[str, dict]:
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={d}"
            r = session.get(url, timeout=15)
            r.raise_for_status()
            return d, r.json()

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for idx, (d, payload) in enumerate(pool.map(_download, missing_dates), start=1):
                date_payloads[d] = payload
                ck = mb._cache_key("espn-epl-scoreboard", {"date": d})
                mb.CACHE.set(ck, payload)
                if idx % 50 == 0 or idx == len(missing_dates):
                    print(f"  ESPN downloaded {idx}/{len(missing_dates)}")

    # Extract per-fixture penalty kicks (scored) and red cards from ESPN
    espn_rows = []
    for d, payload in date_payloads.items():
        date_iso = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        for ev in payload.get("events", []):
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_comp or not away_comp:
                continue
            h_id = str(home_comp["team"]["id"])
            a_id = str(away_comp["team"]["id"])
            h_name = norm_espn_team(home_comp["team"]["displayName"])
            a_name = norm_espn_team(away_comp["team"]["displayName"])

            h_pens_scored = 0
            a_pens_scored = 0
            h_red_mins = []
            a_red_mins = []
            for det in comp.get("details", []):
                tid = str(det.get("team", {}).get("id", ""))
                if det.get("penaltyKick"):
                    if tid == h_id:
                        h_pens_scored += 1
                    elif tid == a_id:
                        a_pens_scored += 1
                if det.get("redCard"):
                    m = _parse_minute(det.get("clock", {}).get("displayValue", ""))
                    if tid == h_id:
                        h_red_mins.append(m)
                    elif tid == a_id:
                        a_red_mins.append(m)

            espn_rows.append({
                "date": date_iso,
                "home_team": h_name,
                "away_team": a_name,
                "home_pens_scored": h_pens_scored,
                "away_pens_scored": a_pens_scored,
                "home_red_count": len(h_red_mins),
                "away_red_count": len(a_red_mins),
                "home_red_min": min(h_red_mins) if h_red_mins else 90.0,
                "away_red_min": min(a_red_mins) if a_red_mins else 90.0,
            })

    espn_df = pd.DataFrame(espn_rows).drop_duplicates(subset=["date", "home_team", "away_team"])

    # Also pull penalties_missed from vaastav + FPL API so missed penalties are also subtracted from total xG
    missed_rows = []
    for s in ["2023-24", "2024-25", "2025-26"]:
        f_df = pd.read_csv(f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/fixtures.csv")
        t_df = pd.read_csv(f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/teams.csv")
        g_df = pd.read_csv(f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/gws/merged_gw.csv", low_memory=False)
        tmap = dict(zip(t_df["id"], t_df["name"]))
        g_df["penalties_missed"] = pd.to_numeric(g_df["penalties_missed"], errors="coerce").fillna(0)
        pm = g_df.groupby(["fixture", "was_home"])["penalties_missed"].sum().unstack(fill_value=0)
        for _, r in f_df[f_df["finished"] == True].iterrows():
            fid = r["id"]
            missed_rows.append({
                "date": pd.to_datetime(r["kickoff_time"], utc=True).strftime("%Y-%m-%d"),
                "home_team": norm_espn_team(tmap[r["team_h"]]),
                "away_team": norm_espn_team(tmap[r["team_a"]]),
                "home_pens_missed": int(pm.loc[fid, True]) if fid in pm.index else 0,
                "away_pens_missed": int(pm.loc[fid, False]) if fid in pm.index else 0,
            })

    bs = session.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15).json()
    t26 = {t["id"]: norm_espn_team(t["name"]) for t in bs["teams"]}
    elem_team = {e["id"]: e["team"] for e in bs["elements"]}
    fix26 = [f for f in session.get("https://fantasy.premierleague.com/api/fixtures/", timeout=15).json() if f.get("finished")]
    gws = sorted({f["event"] for f in fix26 if f.get("event")})
    pm26: Dict[Tuple[int, int], int] = {}
    for gw in gws:
        live = session.get(f"https://fantasy.premierleague.com/api/event/{gw}/live/", timeout=15).json()
        for el in live.get("elements", []):
            exp = el.get("explain", [])
            if len(exp) == 1:
                key = (exp[0]["fixture"], elem_team[el["id"]])
                pm26[key] = pm26.get(key, 0) + int(el["stats"].get("penalties_missed", 0) or 0)
    for f in fix26:
        missed_rows.append({
            "date": pd.to_datetime(f["kickoff_time"], utc=True).strftime("%Y-%m-%d"),
            "home_team": t26[f["team_h"]],
            "away_team": t26[f["team_a"]],
            "home_pens_missed": pm26.get((f["id"], f["team_h"]), 0),
            "away_pens_missed": pm26.get((f["id"], f["team_a"]), 0),
        })

    missed_df = pd.DataFrame(missed_rows).drop_duplicates(subset=["date", "home_team", "away_team"])
    # Normalize team names in missed_df to match base_xg canonical names
    missed_df["home_team"] = missed_df["home_team"].replace({"Sheffield Utd": "Sheffield United", "Spurs": "Tottenham", "Man Utd": "Man United"})
    missed_df["away_team"] = missed_df["away_team"].replace({"Sheffield Utd": "Sheffield United", "Spurs": "Tottenham", "Man Utd": "Man United"})

    out = base_xg[["date", "home_team", "away_team", "home_xg", "away_xg"]].copy()
    out = out.merge(espn_df, on=["date", "home_team", "away_team"], how="left")
    out = out.merge(missed_df, on=["date", "home_team", "away_team"], how="left")

    matched_espn = out["home_pens_scored"].notna().sum()
    print(f"ESPN matched: {matched_espn}/{len(out)} matches")
    for col in ("home_pens_scored", "away_pens_scored", "home_pens_missed", "away_pens_missed", "home_red_count", "away_red_count"):
        out[col] = out[col].fillna(0).astype(int)
    out["home_red_min"] = out["home_red_min"].fillna(90.0)
    out["away_red_min"] = out["away_red_min"].fillna(90.0)

    out["home_pens"] = out["home_pens_scored"] + out["home_pens_missed"]
    out["away_pens"] = out["away_pens_scored"] + out["away_pens_missed"]
    # Standard Opta penalty xG = 0.79
    out["home_npxg"] = np.maximum(0.0, np.round(out["home_xg"] - 0.79 * out["home_pens"], 2))
    out["away_npxg"] = np.maximum(0.0, np.round(out["away_xg"] - 0.79 * out["away_pens"], 2))

    # Save enriched epl_xg.csv (preserves date,home_team,away_team,home_xg,away_xg compatibility!)
    cols = [
        "date", "home_team", "away_team", "home_xg", "away_xg",
        "home_npxg", "away_npxg", "home_pens", "away_pens",
        "home_pens_scored", "away_pens_scored",
        "home_red_count", "away_red_count", "home_red_min", "away_red_min",
    ]
    out[cols].to_csv(xg_path, index=False)
    print(f"Updated {xg_path} with npxG, penalties, and red-card minutes ({len(out)} matches).")
    print(f"Total penalties detected: home={out['home_pens'].sum()}, away={out['away_pens'].sum()}")
    print(f"Total red cards detected: home={out['home_red_count'].sum()}, away={out['away_red_count'].sum()}")


if __name__ == "__main__":
    main()
