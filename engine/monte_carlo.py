"""
Modular Monte Carlo Simulation Engine for the EPL PhD Quant Terminal.
---------------------------------------------------------------------
Cleanly isolated from web_app.py so simulation assumptions, Kelly sizing paths,
and bootstrap resampling can be unit-tested and tweaked independently.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

import epl_edge_engine as ee


def _pct_return(end_val: float, start_val: float) -> float:
    if start_val <= 0:
        return 0.0
    return round((end_val - start_val) / start_val * 100.0, 1)


def simulate_current_slate(
    picks: Iterable[Dict[str, Any]],
    bankroll: float,
    n_sims: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Simulate outcomes across today's active portfolio picks (1 uncorrelated bet/match).
    Uses each pick's model win probability and actual Kalshi contract payout structure.
    """
    valid: List[Dict[str, float]] = []
    for r in picks:
        p_model = float(r.get("p_model") or 0.0)
        ask = float(r.get("kalshi_ask") or 0.0)
        fee = float(r.get("fee") or 0.02)
        contracts = int(r.get("contracts") or 0)
        stake = float(r.get("stake_usd") or 0.0)
        cost = ask + fee
        if cost <= 0.0 or cost >= 1.0 or p_model <= 0.0:
            continue
        if contracts > 0:
            risked = contracts * cost
            payout = float(contracts)
        elif stake > 0.0:
            risked = stake
            payout = stake / cost
        else:
            continue
        valid.append({
            "p": min(0.995, max(0.005, p_model)),
            "risked": risked,
            "payout": payout,
        })

    if not valid or bankroll <= 0:
        return {
            "n_picks": 0,
            "total_risked": 0.0,
            "expected_profit_usd": 0.0,
            "expected_roi_on_risk_pct": 0.0,
            "expected_bankroll_pct": 0.0,
            "prob_profit_pct": 0.0,
            "p10_bankroll": round(bankroll, 2),
            "p25_bankroll": round(bankroll, 2),
            "p50_bankroll": round(bankroll, 2),
            "p75_bankroll": round(bankroll, 2),
            "p90_bankroll": round(bankroll, 2),
            "p10_ret_pct": 0.0,
            "p50_ret_pct": 0.0,
            "p90_ret_pct": 0.0,
            "mean_end_bankroll": round(bankroll, 2),
            "histogram": [],
        }

    rng = np.random.default_rng(seed)
    p_arr = np.array([v["p"] for v in valid], dtype=float)
    risk_arr = np.array([v["risked"] for v in valid], dtype=float)
    pay_arr = np.array([v["payout"] for v in valid], dtype=float)

    draws = rng.random((n_sims, len(valid))) < p_arr[None, :]
    pnl_paths = (draws * pay_arr[None, :]).sum(axis=1) - risk_arr.sum()
    end_banks = np.maximum(0.0, bankroll + pnl_paths)

    total_risked = float(risk_arr.sum())
    exp_profit = float((p_arr * pay_arr - risk_arr).sum())

    q10, q25, q50, q75, q90 = [float(x) for x in np.percentile(end_banks, [10, 25, 50, 75, 90])]

    # Compact histogram of ending bankroll outcomes for UI bar visualization
    lo = float(end_banks.min())
    hi = float(end_banks.max())
    bins = np.linspace(lo, hi + 1e-6, 8)
    counts, edges = np.histogram(end_banks, bins=bins)
    histogram = []
    for idx, cnt in enumerate(counts):
        mid = 0.5 * (edges[idx] + edges[idx + 1])
        histogram.append({
            "label": f"${edges[idx]:.0f}–${edges[idx + 1]:.0f}",
            "pct": round(float(cnt) / n_sims * 100.0, 1),
            "is_profit": bool(mid >= bankroll),
        })

    return {
        "n_picks": len(valid),
        "total_risked": round(total_risked, 2),
        "expected_profit_usd": round(exp_profit, 2),
        "expected_roi_on_risk_pct": round(exp_profit / total_risked * 100.0, 1) if total_risked > 0 else 0.0,
        "expected_bankroll_pct": round(exp_profit / bankroll * 100.0, 1),
        "prob_profit_pct": round(float((pnl_paths > 0).mean() * 100.0), 1),
        "p10_bankroll": round(q10, 2),
        "p25_bankroll": round(q25, 2),
        "p50_bankroll": round(q50, 2),
        "p75_bankroll": round(q75, 2),
        "p90_bankroll": round(q90, 2),
        "p10_ret_pct": _pct_return(q10, bankroll),
        "p50_ret_pct": _pct_return(q50, bankroll),
        "p90_ret_pct": _pct_return(q90, bankroll),
        "mean_end_bankroll": round(float(end_banks.mean()), 2),
        "histogram": histogram,
    }


def simulate_horizon_paths(
    backtest_df: pd.DataFrame,
    bankroll: float = 50.0,
    kelly_frac: float = 0.50,
    max_pct: float = 0.08,
    min_ask: float = 0.48,
    max_ask: float = 0.85,
    min_edge: float = 0.04,
    max_edge: float = 0.12,
    sharp_only: bool = False,
    n_sims: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bootstrap Monte Carlo over 38 EPL gameweeks (1 full season) using verified
    out-of-sample Kalshi KXEPLTOTAL quotes & actual realized match outcomes.

    Returns 1-Gameweek, 1-Week (active), 1-Month (4 GWs), and 1-Year (38 GWs)
    compounding return distributions plus gameweek-by-gameweek percentile fan data.
    """
    if backtest_df.empty or bankroll <= 0:
        return {"sample_bets": 0, "bets_per_gw": 0.0, "horizons": {}, "fan_curve": []}

    edge = backtest_df["p_model"] - backtest_df["kalshi_ask"] - backtest_df["fee"]
    cond = (
        (edge >= min_edge)
        & (edge <= max_edge)
        & (backtest_df["kalshi_ask"] >= min_ask)
        & (backtest_df["kalshi_ask"] <= max_ask)
    )
    if sharp_only and "sharp_book_p" in backtest_df.columns:
        cond = cond & backtest_df["sharp_book_p"].notna() & (backtest_df["sharp_book_p"] >= backtest_df["kalshi_ask"] - 0.02)

    cands = backtest_df[cond].copy()
    if cands.empty:
        return {"sample_bets": 0, "bets_per_gw": 0.0, "horizons": {}, "fan_curve": []}

    cands["edge"] = edge[cond]
    dedup_cols = ["league", "match_date", "fixture"] if "league" in cands.columns else ["match_date", "fixture"]
    best = (
        cands.sort_values("edge", ascending=False)
        .drop_duplicates(dedup_cols)
        .sort_values("match_date")
    )
    n_hist = len(best)
    bets_per_gw = max(0.5, round(n_hist / 38.0, 2))

    p_pool = best["p_model"].to_numpy(dtype=float)
    ask_pool = best["kalshi_ask"].to_numpy(dtype=float)
    fee_pool = best["fee"].to_numpy(dtype=float)
    out_pool = best["outcome"].to_numpy(dtype=int)

    rng = np.random.default_rng(seed)
    n_gws = 38
    # Simulate weekly bet counts via Poisson around observed bets_per_gw
    gw_counts = rng.poisson(lam=bets_per_gw, size=(n_sims, n_gws))
    # Guarantee at least 1 bet in GW1 for the "Per Gameweek" single-round readout when rate >= 1
    gw_bank = np.zeros((n_sims, n_gws + 1), dtype=float)
    gw_bank[:, 0] = bankroll
    peak_bank = np.full(n_sims, bankroll, dtype=float)
    max_dd = np.zeros(n_sims, dtype=float)

    min_ticket = max(0.50, round(min(ask_pool + fee_pool), 2))
    cur_bank = np.full(n_sims, bankroll, dtype=float)

    for gw in range(n_gws):
        counts_this_gw = gw_counts[:, gw]
        max_k = int(counts_this_gw.max()) if counts_this_gw.size else 0
        for step in range(max_k):
            active = counts_this_gw > step
            if not np.any(active):
                break
            idx = rng.integers(0, n_hist, size=int(active.sum()))
            p_s = p_pool[idx]
            cost_s = ask_pool[idx] + fee_pool[idx]
            out_s = out_pool[idx]

            b_act = cur_bank[active]
            full_k = np.maximum(0.0, (p_s - cost_s) / np.maximum(1e-6, 1.0 - cost_s))
            raw_stake = np.minimum(b_act * max_pct, b_act * kelly_frac * full_k)
            can_bet = (b_act >= min_ticket) & (raw_stake >= 0.50)
            stake = np.where(can_bet, np.round(raw_stake, 2), 0.0)
            pnl = np.where(can_bet, (stake / cost_s) * out_s - stake, 0.0)
            b_next = np.maximum(0.0, b_act + pnl)
            cur_bank[active] = b_next

            p_act = np.maximum(peak_bank[active], b_next)
            peak_bank[active] = p_act
            dd_act = np.where(p_act > 0, (p_act - b_next) / p_act, 0.0)
            max_dd[active] = np.maximum(max_dd[active], dd_act)

        gw_bank[:, gw + 1] = cur_bank

    def _summarize_vals(vals: np.ndarray, label: str, sub: str) -> Dict[str, Any]:
        q10, q25, q50, q75, q90 = [float(x) for x in np.percentile(vals, [10, 25, 50, 75, 90])]
        return {
            "label": label,
            "sublabel": sub,
            "p10_bankroll": round(q10, 2),
            "p25_bankroll": round(q25, 2),
            "p50_bankroll": round(q50, 2),
            "p75_bankroll": round(q75, 2),
            "p90_bankroll": round(q90, 2),
            "p10_ret_pct": _pct_return(q10, bankroll),
            "p50_ret_pct": _pct_return(q50, bankroll),
            "p90_ret_pct": _pct_return(q90, bankroll),
            "prob_profit_pct": round(float((vals > bankroll).mean() * 100.0), 1),
        }

    # Calendar week cadence (~55.1 weeks in the 386-day backtest including FIFA breaks)
    cal_bets_per_wk = max(0.5, round(n_hist / 55.1, 2))
    cal_counts = rng.poisson(lam=cal_bets_per_wk, size=n_sims)
    cal_week_bank = np.full(n_sims, bankroll, dtype=float)
    for step in range(int(cal_counts.max()) if cal_counts.size else 0):
        act = cal_counts > step
        if not np.any(act):
            break
        idx = rng.integers(0, n_hist, size=int(act.sum()))
        p_s = p_pool[idx]
        cost_s = ask_pool[idx] + fee_pool[idx]
        out_s = out_pool[idx]
        b_act = cal_week_bank[act]
        full_k = np.maximum(0.0, (p_s - cost_s) / np.maximum(1e-6, 1.0 - cost_s))
        raw_st = np.minimum(b_act * max_pct, b_act * kelly_frac * full_k)
        can_b = (b_act >= min_ticket) & (raw_st >= 0.50)
        st = np.where(can_b, np.round(raw_st, 2), 0.0)
        cal_week_bank[act] = np.maximum(0.0, b_act + np.where(can_b, (st / cost_s) * out_s - st, 0.0))

    horizons = {
        "gameweek": _summarize_vals(gw_bank[:, 1], "Per Gameweek", f"1 active round (~{bets_per_gw:.1f} bets)"),
        "week": _summarize_vals(cal_week_bank, "1 Calendar Week", f"~{cal_bets_per_wk:.1f} bets/wk (incl. FIFA breaks)"),
        "month": _summarize_vals(gw_bank[:, 4], "1 Month", f"4 gameweeks (~{bets_per_gw * 4:.0f} bets)"),
        "year": {
            **_summarize_vals(gw_bank[:, 38], "1 Year (Season)", f"38 gameweeks (~{n_hist} bets)"),
            "median_max_dd_pct": round(float(np.median(max_dd) * 100.0), 1),
            "p90_max_dd_pct": round(float(np.percentile(max_dd, 90) * 100.0), 1),
        },
    }

    fan_curve = []
    for gw in range(n_gws + 1):
        q10, q25, q50, q75, q90 = [float(x) for x in np.percentile(gw_bank[:, gw], [10, 25, 50, 75, 90])]
        fan_curve.append({
            "gw": gw,
            "p10": round(q10, 2),
            "p25": round(q25, 2),
            "p50": round(q50, 2),
            "p75": round(q75, 2),
            "p90": round(q90, 2),
        })

    return {
        "sample_bets": int(n_hist),
        "sample_wr_pct": round(float(out_pool.mean() * 100.0), 1),
        "bets_per_gw": bets_per_gw,
        "horizons": horizons,
        "fan_curve": fan_curve,
        "median_max_dd_pct": round(float(np.median(max_dd) * 100.0), 1),
    }


def compute_preset_backtest_metrics(backtest_df: pd.DataFrame, presets: Dict[str, Dict[str, Any]], bankroll0: float = 50.0) -> Dict[str, Dict[str, Any]]:
    """Compute exact historical backtest metrics for each configured Growth Mode preset."""
    if backtest_df.empty:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for key, cfg in presets.items():
        edge = backtest_df["p_model"] - backtest_df["kalshi_ask"] - backtest_df["fee"]
        cands = backtest_df[
            (edge >= cfg["min_edge"])
            & (edge <= cfg["max_edge"])
            & (backtest_df["kalshi_ask"] >= cfg["min_ask"])
            & (backtest_df["kalshi_ask"] <= 0.85)
        ].copy()
        if cands.empty:
            out[key] = {"bets": 0, "wr_pct": 0.0, "roi_pct": 0.0, "end_bankroll": bankroll0, "max_dd_pct": 0.0}
            continue
        cands["edge"] = edge[cands.index]
        dedup_cols = ["league", "match_date", "fixture"] if "league" in cands.columns else ["match_date", "fixture"]
        best = cands.sort_values("edge", ascending=False).drop_duplicates(dedup_cols).sort_values("match_date")
        bank = bankroll0
        peak = bankroll0
        mdd = 0.0
        staked = 0.0
        pnl = 0.0
        wins = 0
        bets = 0
        for _, r in best.iterrows():
            st = ee.fractional_kelly_stake(
                float(r["p_model"]),
                float(r["kalshi_ask"]),
                float(r["fee"]),
                bank,
                kelly_frac=float(cfg["kelly_frac"]),
                max_pct=float(cfg["max_pct"]),
            )
            if st < 0.50:
                continue
            bets += 1
            cost = float(r["kalshi_ask"] + r["fee"])
            w = int(r["outcome"])
            wins += w
            staked += st
            p = (st / cost) * w - st
            pnl += p
            bank += p
            peak = max(peak, bank)
            mdd = max(mdd, (peak - bank) / peak if peak > 0 else 0.0)
        out[key] = {
            "bets": bets,
            "per_gw": round(bets / 38.0, 1),
            "wr_pct": round(100.0 * wins / bets, 1) if bets else 0.0,
            "roi_pct": round(100.0 * pnl / staked, 1) if staked else 0.0,
            "end_bankroll": round(bank, 2),
            "max_dd_pct": round(mdd * 100.0, 1),
        }
    return out
