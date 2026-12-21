"""
Static Snapshot & GitHub Pages Exporter for ernestokorie.com/soccer
-------------------------------------------------------------------
Reuses web_app.py and epl_edge_engine.py directly (zero duplicated logic) to export
JSON payloads so the dashboard runs completely free ($0) on GitHub Pages and stays
fresh via scheduled GitHub Actions updates.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import epl_edge_engine as ee
import monte_carlo as mc
import web_app as wa

ROOT_DIR = Path(__file__).resolve().parent


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def export_site(out_dir: Path, copy_web: bool = True, offline: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if copy_web:
        for fname in ("index.html", "styles.css", "app.js"):
            src = ROOT_DIR / "web" / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

    # 1. Fetch fresh live Kalshi + ESPN + FPL signals (or load latest_paper_scan.csv offline)
    if offline and (ROOT_DIR / "latest_paper_scan.csv").exists():
        raw_df = pd.read_csv(ROOT_DIR / "latest_paper_scan.csv")
        updated_utc = pd.Timestamp.fromtimestamp((ROOT_DIR / "latest_paper_scan.csv").stat().st_mtime, tz="UTC").isoformat()
    else:
        raw_df, updated_utc = ee.fetch_all_raw_signals(sync_xg=True, include_euro=True)
        if not raw_df.empty:
            raw_df.to_csv(ROOT_DIR / "latest_paper_scan.csv", index=False)

    signals = _clean_json(raw_df.replace({np.nan: None}).to_dict(orient="records")) if not raw_df.empty else []
    (data_dir / "raw_signals.json").write_text(
        json.dumps({"updated_utc": updated_utc, "signals": signals}),
        encoding="utf-8",
    )

    # 2. Export configs, backtests, and long-term Monte Carlo curves per league selection
    league_views = {
        "ALL": ("ALL", ["EPL", "La Liga"]),
        "EPL": ("EPL", ["EPL"]),
        "La_Liga": ("La Liga", ["La Liga"]),
    }
    configs: dict[str, Any] = {}
    mc_presets: dict[str, Any] = {}

    for lkey, (param, sel_leagues) in league_views.items():
        configs[lkey] = _clean_json(wa.get_config(leagues=param))
        bt_payload = _clean_json(wa.api_backtest(leagues=param))
        (data_dir / f"backtest_{lkey}.json").write_text(json.dumps(bt_payload), encoding="utf-8")

        bt_df = wa._load_backtest_df(sel_leagues)
        mc_presets[lkey] = {}
        for pkey, pcfg in wa.STRATEGY_PRESETS.items():
            lt = mc.simulate_horizon_paths(
                bt_df,
                bankroll=50.0,
                kelly_frac=float(pcfg["kelly_frac"]),
                max_pct=float(pcfg["max_pct"]),
                min_ask=float(pcfg["min_ask"]),
                min_edge=float(pcfg["min_edge"]),
                max_edge=float(pcfg["max_edge"]),
                sharp_only=False,
                n_sims=1200,
            )
            mc_presets[lkey][pkey] = _clean_json(lt)

    (data_dir / "config.json").write_text(json.dumps(configs), encoding="utf-8")
    (data_dir / "mc_presets.json").write_text(json.dumps(mc_presets), encoding="utf-8")
    print(f"Exported static site bundle to {out_dir} ({len(signals)} signals, updated {updated_utc}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export soccer quant dashboard static JSON snapshot")
    parser.add_argument("--out", default=str(ROOT_DIR / "ernestokorie.com" / "soccer"), help="Target directory")
    parser.add_argument("--no-copy-web", action="store_true", help="Only update data/*.json without copying web assets")
    parser.add_argument("--offline", action="store_true", help="Reuse local latest_paper_scan.csv instead of hitting APIs")
    args = parser.parse_args()
    export_site(Path(args.out), copy_web=not args.no_copy_web, offline=args.offline)


if __name__ == "__main__":
    main()
