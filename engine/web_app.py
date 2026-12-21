"""
Local Modular Web Dashboard Backend (FastAPI) for the EPL PhD Quant Engine.
---------------------------------------------------------------------------
Usage:
  py e:/Premier/web_app.py
Then open: http://127.0.0.1:8000

Modular Design:
- Model math, pricing & edge rules live cleanly in epl_edge_engine.py.
- Strategy presets & API endpoints live here in web_app.py.
- Journal persistence & Kalshi auto-settlement live in bet_tracker.py.
- Frontend UI lives cleanly in web/index.html, web/styles.css, web/app.js.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
sys.path.insert(0, str(ROOT_DIR))

import epl_edge_engine as ee
import bet_tracker as bt
import monte_carlo as mc


# Add or modify strategy presets right here without touching the UI or model code
STRATEGY_PRESETS: Dict[str, Dict[str, Any]] = {
    "high_win_rate": {
        "label": "High Win-Rate",
        "tag": "Recommended for $50",
        "risk_level": "Moderate",
        "return_style": "Steady Wins",
        "summary": "Only buys tickets priced 48c or higher (~75% win rate). Sizes up to 8% per match using Half-Kelly.",
        "best_for": "First-time & small accounts wanting fewer losing streaks and smoother growth.",
        "kelly_frac": 0.50,
        "max_pct": 0.08,
        "min_ask": 0.48,
        "min_edge": 0.04,
        "max_edge": 0.11,
    },
    "balanced_growth": {
        "label": "Balanced Growth",
        "tag": "Highest Historical ROI",
        "risk_level": "Moderate-High",
        "return_style": "Max Compounding",
        "summary": "Unlocks cheaper 35c-47c value tickets (~66% win rate, higher payout multiple). Caps risk at 6% per match.",
        "best_for": "Traders chasing maximum 1-year compounding who can stomach occasional 2-3 loss dips.",
        "kelly_frac": 0.50,
        "max_pct": 0.06,
        "min_ask": 0.35,
        "min_edge": 0.04,
        "max_edge": 0.11,
    },
    "conservative": {
        "label": "Capital Preservation",
        "tag": "Lowest Drawdown",
        "risk_level": "Low",
        "return_style": "Protect Principal",
        "summary": "Quarter-Kelly sizing capped at 2.5% per match across 35c+ tickets. Keeps drawdowns tightly capped (~7% max dip).",
        "best_for": "Larger balances ($500+) or cautious traders prioritizing capital safety over speed.",
        "kelly_frac": 0.25,
        "max_pct": 0.025,
        "min_ask": 0.35,
        "min_edge": 0.04,
        "max_edge": 0.11,
    },
}

app = FastAPI(title="EPL & La Liga PhD Quant & Kalshi Dashboard", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ernestokorie.com",
        "https://www.ernestokorie.com",
        "http://localhost:8505",
        "http://127.0.0.1:8505",
        "*",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

ALL_TOP5_NAMES = list(ee.TOP5_LEAGUES.keys())


def _parse_leagues_param(leagues: str) -> list[str]:
    txt = str(leagues or "ALL").strip()
    if not txt or txt.upper() == "ALL":
        return ALL_TOP5_NAMES
    chosen = [x.strip() for x in txt.split(",") if x.strip() in ee.TOP5_LEAGUES]
    return chosen or ALL_TOP5_NAMES

_SCAN_LOCK = threading.Lock()
_SCAN_CACHE: Dict[str, Any] = {
    "raw_df": pd.DataFrame(),
    "fetched_at": 0.0,
    "iso_time": None,
}
RAW_CACHE_TTL_SECONDS = 300


def _clean_records(df: pd.DataFrame) -> list:
    if df.empty:
        return []
    safe = df.replace({np.nan: None})
    return safe.to_dict(orient="records")


def _load_or_fetch_raw(force: bool = False) -> tuple[pd.DataFrame, str]:
    now_m = time.monotonic()
    with _SCAN_LOCK:
        cached_df = _SCAN_CACHE["raw_df"]
        age = now_m - _SCAN_CACHE["fetched_at"]
        if not force and not cached_df.empty and age < RAW_CACHE_TTL_SECONDS:
            return cached_df, str(_SCAN_CACHE["iso_time"])

        # Fast startup seed from recent CSV (<15 min old) if it contains full Top-5 TIER1_LIVE data
        csv_path = ROOT_DIR / "latest_paper_scan.csv"
        if not force and cached_df.empty and csv_path.exists():
            file_age = time.time() - csv_path.stat().st_mtime
            if file_age < 900:
                df_seed = pd.read_csv(csv_path)
                if "league" in df_seed.columns:
                    df_seed = df_seed[df_seed["league"].isin(ALL_TOP5_NAMES)].copy()
                if "kalshi_ui" in df_seed.columns and not df_seed.empty and (df_seed["tier"] == "TIER1_LIVE").all():
                    iso = pd.Timestamp.fromtimestamp(csv_path.stat().st_mtime, tz="UTC").isoformat()
                    _SCAN_CACHE["raw_df"] = df_seed
                    _SCAN_CACHE["fetched_at"] = now_m
                    _SCAN_CACHE["iso_time"] = iso
                    return df_seed, iso

        raw_df, iso = ee.fetch_all_raw_signals(sync_xg=force, include_euro=True)
        _SCAN_CACHE["raw_df"] = raw_df
        _SCAN_CACHE["fetched_at"] = time.monotonic()
        _SCAN_CACHE["iso_time"] = iso
        return raw_df, iso


class LogBetRequest(BaseModel):
    ticker: str
    series: str
    fixture: str
    kalshi_ui: str
    side: str
    kickoff_et: Optional[str] = ""
    p_model: Optional[float] = None
    espn_book: Optional[float] = None
    kalshi_ask: float
    fee: float = 0.02
    contracts: int
    stake_usd: float
    preset_mode: Optional[str] = ""
    notes: Optional[str] = ""


class SettleManualRequest(BaseModel):
    status: str


def _load_backtest_df(leagues: Optional[list[str]] = None) -> pd.DataFrame:
    top5_path = ROOT_DIR / "top5_phd_ensemble_backtest.csv"
    ens_path = ROOT_DIR / "multiline_phd_ensemble_backtest.csv"
    if top5_path.exists():
        df = pd.read_csv(top5_path)
    elif ens_path.exists():
        df = pd.read_csv(ens_path)
        if "league" not in df.columns:
            df["league"] = "EPL"
    else:
        return pd.DataFrame()
    if leagues and "league" in df.columns:
        df = df[df["league"].isin(leagues)].copy()
    return df


@app.get("/")
@app.get("/soccer")
@app.get("/soccer/")
def serve_index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/styles.css")
@app.get("/soccer/styles.css")
def serve_styles() -> FileResponse:
    return FileResponse(str(WEB_DIR / "styles.css"), media_type="text/css")


@app.get("/app.js")
@app.get("/soccer/app.js")
def serve_app_js() -> FileResponse:
    return FileResponse(str(WEB_DIR / "app.js"), media_type="application/javascript")


@app.get("/api/config")
def get_config(leagues: str = Query("ALL")) -> Dict[str, Any]:
    sel = _parse_leagues_param(leagues)
    bt_df = _load_backtest_df(sel)
    preset_stats = mc.compute_preset_backtest_metrics(bt_df, STRATEGY_PRESETS, bankroll0=50.0) if not bt_df.empty else {}
    return {
        "presets": STRATEGY_PRESETS,
        "preset_stats": preset_stats,
        "leagues": ALL_TOP5_NAMES,
        "selected_leagues": sel,
        "series_priority": ee.SERIES_PRIORITY,
        "default_bankroll": 50.0,
    }


def _attach_match_alternatives(
    sig_df: pd.DataFrame,
    picks_records: list[dict],
    min_ask: float,
    min_edge: float,
    max_edge: float,
) -> list[dict]:
    """Attach runner-up / near-miss markets on the same fixture without breaking 1-bet/match cap."""
    if not picks_records or sig_df.empty:
        return picks_records

    safe_all = sig_df.replace({np.nan: None}).to_dict(orient="records")
    by_match: Dict[tuple, list[dict]] = {}
    for row in safe_all:
        key = (row.get("league"), row.get("fixture"), row.get("close_utc"))
        by_match.setdefault(key, []).append(row)

    for p in picks_records:
        key = (p.get("league"), p.get("fixture"), p.get("close_utc"))
        alts: list[tuple[int, float, dict]] = []
        for r in by_match.get(key, []):
            if r.get("ticker") == p.get("ticker") and r.get("side") == p.get("side"):
                continue
            sig = str(r.get("signal") or "")
            edge = float(r.get("net_edge") or 0.0)
            ask_c = int(round(float(r.get("kalshi_ask") or 0.0) * 100))
            if not (sig.startswith("PLAY") or sig in ("OUT_OF_BAND", "CAP_PASS") or edge >= 0.025):
                continue

            if sig.startswith("PLAY"):
                rank, tag, desc = 0, "Backup Play", "Qualified play — lower series/edge priority"
            elif sig == "OUT_OF_BAND":
                rank, tag, desc = 1, f"Ask {ask_c}c", f"Outside {int(round(min_ask * 100))}c min price filter"
            elif sig == "CAP_PASS":
                rank, tag, desc = 2, "Over Cap", f"Edge > {int(round(max_edge * 100))}% cap (verify news)"
            else:
                rank, tag, desc = 3, "Near Gate", f"Below {min_edge * 100:.1f}% edge floor"

            alts.append((
                rank,
                -edge,
                {
                    **r,
                    "reason_tag": tag,
                    "reason_desc": desc,
                },
            ))
        alts.sort(key=lambda t: (t[0], t[1]))
        p["alternatives"] = [item for _, _, item in alts[:8]]
    return picks_records


@app.get("/api/scan")
def api_scan(
    bankroll: float = Query(50.0, gt=0.0, le=1_000_000.0),
    kelly: float = Query(0.50, gt=0.0, le=1.0),
    max_pct: float = Query(0.08, gt=0.005, le=0.25),
    min_ask: float = Query(0.48, ge=0.05, le=0.90),
    min_edge: float = Query(0.04, ge=0.01, le=0.20),
    max_edge: float = Query(0.11, ge=0.04, le=0.30),
    sharp_only: bool = Query(False),
    leagues: str = Query("ALL"),
) -> Dict[str, Any]:
    sel = _parse_leagues_param(leagues)
    raw_df, iso_time = _load_or_fetch_raw(force=False)
    sig_df, picks_df = ee.evaluate_signals_df(
        raw_df,
        bankroll=bankroll,
        min_edge=min_edge,
        max_edge=max_edge,
        min_ask=min_ask,
        kelly_frac=kelly,
        max_pct=max_pct,
        require_sharp=sharp_only,
        leagues=sel,
    )
    picks_records = _attach_match_alternatives(
        sig_df,
        _clean_records(picks_df),
        min_ask=min_ask,
        min_edge=min_edge,
        max_edge=max_edge,
    )
    slate_mc = mc.simulate_current_slate(picks_records, bankroll=bankroll, n_sims=3000)

    return {
        "updated_utc": iso_time,
        "params": {
            "bankroll": bankroll, "kelly": kelly, "max_pct": max_pct,
            "min_ask": min_ask, "min_edge": min_edge, "max_edge": max_edge,
            "sharp_only": sharp_only, "leagues": sel,
        },
        "picks": picks_records,
        "slate_mc": slate_mc,
        "counts": {
            "picks": int(len(picks_df)),
            "scanned_contracts": int(len(sig_df)),
        },
    }


@app.get("/api/montecarlo")
def api_montecarlo(
    bankroll: float = Query(50.0, gt=0.0, le=1_000_000.0),
    kelly: float = Query(0.50, gt=0.0, le=1.0),
    max_pct: float = Query(0.08, gt=0.005, le=0.25),
    min_ask: float = Query(0.48, ge=0.05, le=0.90),
    min_edge: float = Query(0.04, ge=0.01, le=0.20),
    max_edge: float = Query(0.11, ge=0.04, le=0.30),
    sharp_only: bool = Query(False),
    leagues: str = Query("ALL"),
) -> Dict[str, Any]:
    sel = _parse_leagues_param(leagues)
    bt_df = _load_backtest_df(sel)
    if bt_df.empty:
        raise HTTPException(status_code=404, detail="Backtest CSV not found.")
    raw_df, _ = _load_or_fetch_raw(force=False)
    _, picks_df = ee.evaluate_signals_df(
        raw_df,
        bankroll=bankroll,
        min_edge=min_edge,
        max_edge=max_edge,
        min_ask=min_ask,
        kelly_frac=kelly,
        max_pct=max_pct,
        require_sharp=sharp_only,
        leagues=sel,
    )
    picks_records = _clean_records(picks_df)
    return {
        "slate": mc.simulate_current_slate(picks_records, bankroll=bankroll, n_sims=3000),
        "long_term": mc.simulate_horizon_paths(
            bt_df,
            bankroll=bankroll,
            kelly_frac=kelly,
            max_pct=max_pct,
            min_ask=min_ask,
            min_edge=min_edge,
            max_edge=max_edge,
            sharp_only=sharp_only,
            n_sims=2000,
        ),
    }


@app.post("/api/refresh")
def api_refresh(sync_xg: bool = Query(True)) -> Dict[str, Any]:
    raw_df, iso_time = _load_or_fetch_raw(force=True)
    # Persist updated CSVs too so CLI and Web share identical snapshots
    if not raw_df.empty:
        sig_df, picks_df = ee.evaluate_signals_df(raw_df, bankroll=50.0, min_ask=0.48, kelly_frac=0.50, max_pct=0.08)
        sig_df.to_csv(ROOT_DIR / "latest_paper_scan.csv", index=False)
        picks_df.to_csv(ROOT_DIR / "recommended_bets_today.csv", index=False)
    return {"status": "ok", "updated_utc": iso_time, "total_markets": int(len(raw_df))}


@app.get("/api/backtest")
def api_backtest(leagues: str = Query("ALL")) -> Dict[str, Any]:
    sel = _parse_leagues_param(leagues)
    ens = _load_backtest_df(sel)
    full_top5 = _load_backtest_df(None)
    if ens.empty:
        raise HTTPException(status_code=404, detail="Backtest CSV not found. Run `py epl_edge_engine.py backtest` first.")

    base_path = ROOT_DIR / "multiline_npxg_backtest.csv"
    base = pd.read_csv(base_path) if base_path.exists() else pd.DataFrame()

    line_rows = []
    for ln, grp in ens.groupby("line"):
        bets = grp[grp["bet_placed"]]
        pnl = float(bets["pnl"].sum())
        staked = len(bets) * 100.0
        line_rows.append({
            "line": float(ln),
            "quotes": int(len(grp)),
            "brier": round(float(grp["brier"].mean()), 4),
            "mkt_brier": round(float(grp["market_brier"].dropna().mean()), 4),
            "bets": int(len(bets)),
            "wins": int(bets["outcome"].sum()) if len(bets) else 0,
            "wr_pct": round(float(bets["outcome"].mean() * 100.0), 1) if len(bets) else 0.0,
            "roi_pct": round(pnl / staked * 100.0, 2) if staked else 0.0,
        })

    by_league = []
    if not full_top5.empty and "league" in full_top5.columns:
        for lg in ALL_TOP5_NAMES:
            grp = full_top5[full_top5["league"] == lg]
            if grp.empty:
                continue
            edge = grp["p_model"] - grp["kalshi_ask"] - grp["fee"]
            cands = grp[(edge >= 0.04) & (edge <= 0.12) & (grp["kalshi_ask"] >= 0.35) & (grp["kalshi_ask"] <= 0.85)].copy()
            cands["edge"] = edge[cands.index]
            best = cands.sort_values("edge", ascending=False).drop_duplicates(["match_date", "fixture"])
            staked = len(best) * 100.0
            pnl = float(sum((100.0 / (float(r["kalshi_ask"]) + float(r["fee"]))) * int(r["outcome"]) - 100.0 for _, r in best.iterrows()))
            by_league.append({
                "league": lg,
                "quotes": int(len(grp)),
                "brier": round(float(grp["brier"].mean()), 4),
                "mkt_brier": round(float(grp["market_brier"].dropna().mean()), 4),
                "bets": int(len(best)),
                "wr_pct": round(float(best["outcome"].mean() * 100.0), 1) if len(best) else 0.0,
                "roi_pct": round(pnl / staked * 100.0, 1) if staked else 0.0,
            })

    # Equity curve on selected leagues Ask [0.35-0.85]
    edge = ens["p_model"] - ens["kalshi_ask"] - ens["fee"]
    cands = ens[(edge >= 0.04) & (edge <= 0.12) & (ens["kalshi_ask"] >= 0.35) & (ens["kalshi_ask"] <= 0.85)].copy()
    cands["edge"] = edge[cands.index]
    dedup = ["league", "match_date", "fixture"] if "league" in cands.columns else ["match_date", "fixture"]
    best = cands.sort_values("edge", ascending=False).drop_duplicates(dedup).sort_values("match_date")

    def _curve(bank0: float, k_frac: float, max_pct: float) -> list:
        b = bank0
        pts = [{"step": 0, "date": "Start", "bankroll": round(b, 2), "fixture": "Initial Cash"}]
        for idx, (_, r) in enumerate(best.iterrows(), start=1):
            st = ee.fractional_kelly_stake(float(r["p_model"]), float(r["kalshi_ask"]), float(r["fee"]), b, kelly_frac=k_frac, max_pct=max_pct)
            if st < 0.50:
                continue
            cost = float(r["kalshi_ask"] + r["fee"])
            b += (st / cost) * int(r["outcome"]) - st
            pts.append({"step": idx, "date": str(r["match_date"]), "bankroll": round(b, 2), "fixture": str(r["fixture"])})
        return pts

    return {
        "overall": {
            "quotes": int(len(ens)),
            "ens_brier": round(float(ens["brier"].mean()), 4),
            "base_brier": round(float(base["brier"].mean()), 4) if not base.empty else None,
            "mkt_brier": round(float(ens["market_brier"].dropna().mean()), 4),
            "ens_logloss": round(float(ens["log_loss"].mean()), 4),
            "mkt_logloss": round(float(ens["market_log_loss"].dropna().mean()), 4),
        },
        "by_line": line_rows,
        "by_league": by_league,
        "portfolio_5k": ee.simulate_portfolio_summary(ens, min_ask=0.35, max_ask=0.85, bankroll0=5000.0),
        "curve_5k": _curve(5000.0, 0.25, 0.025),
        "curve_50_growth": _curve(50.0, 0.50, 0.06),
    }


@app.get("/api/bets")
def api_get_bets() -> Dict[str, Any]:
    return {"bets": bt.list_bets(), "summary": bt.get_summary()}


@app.post("/api/bets")
def api_add_bet(req: LogBetRequest) -> Dict[str, Any]:
    saved = bt.add_bet(req.model_dump())
    return {"bet": saved, "summary": bt.get_summary()}


@app.post("/api/bets/settle")
def api_auto_settle() -> Dict[str, Any]:
    res = bt.auto_settle_open_bets()
    return {**res, "bets": bt.list_bets(), "summary": bt.get_summary()}


@app.patch("/api/bets/{bet_id}")
def api_manual_settle(bet_id: int, req: SettleManualRequest) -> Dict[str, Any]:
    try:
        row = bt.settle_manual(bet_id, req.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not row:
        raise HTTPException(status_code=404, detail="Bet not found")
    return {"bet": row, "summary": bt.get_summary()}


@app.delete("/api/bets/{bet_id}")
def api_delete_bet(bet_id: int) -> Dict[str, Any]:
    if not bt.delete_bet(bet_id):
        raise HTTPException(status_code=404, detail="Bet not found")
    return {"deleted": bet_id, "summary": bt.get_summary()}


def main() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    env_port = os.environ.get("PORT") or os.environ.get("KALSHI_QUANT_PORT")
    host = os.environ.get("KALSHI_QUANT_HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    port = int(env_port or "8505")
    print(f"\n  EPL PhD Quant Web App running at -> http://{host}:{port}\n")
    if os.environ.get("NO_BROWSER") != "1" and not os.environ.get("PORT"):
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
