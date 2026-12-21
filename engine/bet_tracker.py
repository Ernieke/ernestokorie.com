"""
SQLite Bet Journal & Automatic Kalshi Settlement Module.
Isolated from the API cache DB so clearing caches never touches logged bets.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT_DIR = Path(__file__).resolve().parent
JOURNAL_DB_PATH = ROOT_DIR / "cache" / "bet_journal.sqlite3"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _connect() -> sqlite3.Connection:
    JOURNAL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(JOURNAL_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            kickoff_et TEXT,
            ticker TEXT NOT NULL,
            series TEXT NOT NULL,
            fixture TEXT NOT NULL,
            kalshi_ui TEXT NOT NULL,
            side TEXT NOT NULL,
            p_model REAL,
            espn_book REAL,
            kalshi_ask REAL NOT NULL,
            fee REAL NOT NULL,
            contracts INTEGER NOT NULL,
            stake_usd REAL NOT NULL,
            preset_mode TEXT,
            status TEXT NOT NULL DEFAULT 'OPEN',
            settled_result TEXT,
            pnl_usd REAL DEFAULT 0.0,
            notes TEXT DEFAULT ''
        )
        """
    )
    conn.commit()
    return conn


def expected_winning_result(side: str, kalshi_ui: str = "") -> str:
    """Determine whether Kalshi resolution 'yes' or 'no' wins this ticket."""
    if "-> Click NO" in kalshi_ui or side.startswith(("UNDER", "BTTS_NO", "NO:")):
        return "no"
    return "yes"


def add_bet(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Insert a new logged ticket into the SQLite journal and return the saved row."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    contracts = max(1, int(payload["contracts"]))
    ask = float(payload["kalshi_ask"])
    fee = float(payload.get("fee", 0.02))
    stake = round(float(payload.get("stake_usd") or contracts * (ask + fee)), 2)

    with closing(_connect()) as conn:
        cur = conn.execute(
            """
            INSERT INTO bets (
                created_at, kickoff_et, ticker, series, fixture, kalshi_ui, side,
                p_model, espn_book, kalshi_ask, fee, contracts, stake_usd, preset_mode, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                str(payload.get("kickoff_et", "")),
                str(payload["ticker"]),
                str(payload.get("series", "")),
                str(payload["fixture"]),
                str(payload.get("kalshi_ui", "")),
                str(payload["side"]),
                payload.get("p_model"),
                payload.get("espn_book"),
                ask,
                fee,
                contracts,
                stake,
                str(payload.get("preset_mode", "")),
                str(payload.get("notes", "")),
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM bets WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def list_bets() -> List[Dict[str, Any]]:
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM bets ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def delete_bet(bet_id: int) -> bool:
    with closing(_connect()) as conn:
        cur = conn.execute("DELETE FROM bets WHERE id = ?", (bet_id,))
        conn.commit()
        return cur.rowcount > 0


def settle_manual(bet_id: int, status: str) -> Optional[Dict[str, Any]]:
    """Manually mark a bet WON, LOST, or VOID (refund)."""
    status_u = status.upper()
    if status_u not in ("WON", "LOST", "VOID", "OPEN"):
        raise ValueError("status must be WON, LOST, VOID, or OPEN")
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM bets WHERE id = ?", (bet_id,)).fetchone()
        if not row:
            return None
        contracts = int(row["contracts"])
        stake = float(row["stake_usd"])
        if status_u == "WON":
            pnl = round(contracts * 1.0 - stake, 2)
            res = "manual_win"
        elif status_u == "LOST":
            pnl = round(-stake, 2)
            res = "manual_loss"
        else:
            pnl = 0.0
            res = None if status_u == "OPEN" else "void"
        conn.execute(
            "UPDATE bets SET status = ?, settled_result = ?, pnl_usd = ? WHERE id = ?",
            (status_u, res, pnl, bet_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM bets WHERE id = ?", (bet_id,)).fetchone()
    return dict(updated)


def _fetch_kalshi_result(session: requests.Session, ticker: str) -> Optional[str]:
    for url in (f"{KALSHI_BASE}/markets/{ticker}", f"{KALSHI_BASE}/historical/markets/{ticker}"):
        try:
            r = session.get(url, timeout=10)
            if r.status_code == 200:
                mkt = r.json().get("market") or r.json()
                res = mkt.get("result")
                if res in ("yes", "no"):
                    return res
        except Exception:
            continue
    return None


def auto_settle_open_bets() -> Dict[str, int]:
    """Query Kalshi for every OPEN bet and settle any resolved contracts automatically."""
    with closing(_connect()) as conn:
        open_rows = conn.execute("SELECT * FROM bets WHERE status = 'OPEN'").fetchall()
        if not open_rows:
            return {"checked": 0, "settled": 0}
        session = requests.Session()
        session.headers.update({"Accept": "application/json"})
        settled_cnt = 0
        for row in open_rows:
            res = _fetch_kalshi_result(session, row["ticker"])
            if res not in ("yes", "no"):
                continue
            win_target = expected_winning_result(row["side"], row["kalshi_ui"])
            won = res == win_target
            pnl = round(int(row["contracts"]) * 1.0 - float(row["stake_usd"]), 2) if won else round(-float(row["stake_usd"]), 2)
            conn.execute(
                "UPDATE bets SET status = ?, settled_result = ?, pnl_usd = ? WHERE id = ?",
                ("WON" if won else "LOST", res, pnl, row["id"]),
            )
            settled_cnt += 1
        conn.commit()
    return {"checked": len(open_rows), "settled": settled_cnt}


def get_summary() -> Dict[str, Any]:
    bets = list_bets()
    settled = [b for b in bets if b["status"] in ("WON", "LOST")]
    open_b = [b for b in bets if b["status"] == "OPEN"]
    wins = sum(1 for b in settled if b["status"] == "WON")
    staked_settled = sum(float(b["stake_usd"]) for b in settled)
    realized_pnl = sum(float(b["pnl_usd"]) for b in settled)
    open_risk = sum(float(b["stake_usd"]) for b in open_b)
    return {
        "total_logged": len(bets),
        "open_count": len(open_b),
        "open_exposure_usd": round(open_risk, 2),
        "settled_count": len(settled),
        "wins": wins,
        "losses": len(settled) - wins,
        "win_rate_pct": round(100.0 * wins / len(settled), 1) if settled else 0.0,
        "realized_pnl_usd": round(realized_pnl, 2),
        "realized_roi_pct": round(100.0 * realized_pnl / staked_settled, 1) if staked_settled else 0.0,
    }
