"""
Kalshi Soccer (EPL) Walk-Forward Dixon-Coles Model & Backtester MVP
------------------------------------------------------------------
1. Downloads public EPL match results (football-data.co.uk) across recent seasons.
2. Pulls settled & open Kalshi KXEPLGAME markets (Home / Away / Tie) via public v2 REST API.
3. Fetches pre-kickoff candlestick ask prices (accounting for Kalshi's 2026 fixed-point
   dollar strings & live vs. historical endpoints).
4. Runs a strict point-in-time walk-forward backtest (no look-ahead bias) using a
   time-decayed Dixon-Coles Poisson scoreline model.
5. Evaluates match-result and Over/Under 2.5 Kalshi contracts.
6. Optionally blends local Understat/FBref xG exports into model fitting.
7. Caches reusable historical inputs and model fits locally with freshness checks.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import math
import re
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import scipy
from scipy.optimize import minimize
from scipy.stats import poisson

# ==============================================================================
# CONFIGURATION
# ==============================================================================

KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES_TICKER = "KXEPLGAME"  # Kalshi English Premier League 90-min match series
TOTALS_SERIES_TICKER = "KXEPLTOTAL"
XG_DATA_PATH = Path(__file__).resolve().parent / "epl_xg.csv"

# football-data.co.uk EPL season codes (23/24, 24/25, 25/26, 26/27)
EPL_SEASONS = ["2324", "2425", "2526", "2627"]

# Model & Backtest Hyperparameters
HALF_LIFE_DAYS = 180.0       # Exponential time-decay weight for older matches
MAX_GOALS = 8                # Truncation ceiling for scoreline matrix (0..8 goals)
XG_BLEND_WEIGHT = 0.7        # Blend xG with actual goals when xG is available
MIN_TRAIN_MATCHES = 250      # Minimum historical matches before making predictions
MIN_TEAM_MATCHES = 10        # Require enough EPL history for both teams before betting
MIN_EDGE = 0.04              # Minimum net edge (4.0 cents / 4% after fees) to trigger a bet
MAX_EDGE = 0.15              # Reject unusually large edges pending better information
ENTRY_HOURS_BEFORE = 2       # Simulated entry window before scheduled kickoff
FALLBACK_ENTRY_HOURS_BEFORE_CLOSE = 12  # Conservative fallback if source kickoff time is missing
STAKE_PER_BET = 100.0        # Flat $100 stake per simulated contract position
RIDGE_STRENGTH = 1.0         # L2 shrinkage for team attack/defense ratings
ACTIVE_SEASON_CACHE_SECONDS = 6 * 60 * 60
COMPLETED_SEASON_CACHE_SECONDS = 30 * 24 * 60 * 60
MARKET_LIST_CACHE_SECONDS = 6 * 60 * 60
SETTLED_MARKET_CACHE_SECONDS = 15 * 60
PAST_CANDLE_CACHE_SECONDS = 30 * 24 * 60 * 60
CACHE_PATH = Path(__file__).resolve().parent / "cache" / "premier_backtest.sqlite3"


class PersistentCache:
    def __init__(self, path: Path):
        self.path = path
        self.connection: Optional[sqlite3.Connection] = None
        self.disabled = False
        self.hits = 0
        self.misses = 0
        self._lock = threading.RLock()

    def _connect(self) -> Optional[sqlite3.Connection]:
        with self._lock:
            if self.disabled:
                return None
            if self.connection is not None:
                return self.connection
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.connection = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS cache_entries "
                    "(cache_key TEXT PRIMARY KEY, created_at REAL NOT NULL, payload TEXT NOT NULL)"
                )
                self.connection.commit()
            except (OSError, sqlite3.Error) as exc:
                self.disabled = True
                print(f"[Cache] Disabled; continuing without cache ({exc})")
                return None
            return self.connection

    def get(self, key: str, ttl_seconds: Optional[int] = None) -> Any:
        with self._lock:
            connection = self._connect()
            if connection is None:
                return None
            try:
                row = connection.execute(
                    "SELECT created_at, payload FROM cache_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    self.misses += 1
                    return None
                created_at, payload = row
                if ttl_seconds is not None and time.time() - created_at > ttl_seconds:
                    connection.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                    connection.commit()
                    self.misses += 1
                    return None
                self.hits += 1
                return json.loads(payload)
            except sqlite3.Error as exc:
                self._disable(exc)
                return None
            except json.JSONDecodeError as exc:
                print(f"[Cache] Ignoring corrupt entry ({exc})")
                try:
                    connection.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                    connection.commit()
                except sqlite3.Error as db_exc:
                    self._disable(db_exc)
                return None

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            connection = self._connect()
            if connection is None:
                return
            payload = json.dumps(value, separators=(",", ":"), sort_keys=True)
            try:
                connection.execute(
                    "INSERT OR REPLACE INTO cache_entries (cache_key, created_at, payload) VALUES (?, ?, ?)",
                    (key, time.time(), payload),
                )
                connection.commit()
            except sqlite3.Error as exc:
                self._disable(exc)

    def _disable(self, error: Exception) -> None:
        with self._lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            self.disabled = True
            print(f"[Cache] Disabled; continuing without cache ({error})")

    def close(self) -> None:
        with self._lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None


def _cache_key(namespace: str, data: dict) -> str:
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


def _season_cache_ttl(code: str) -> int:
    try:
        season_start = 2000 + int(code[:2])
    except ValueError:
        return ACTIVE_SEASON_CACHE_SECONDS
    now = datetime.now(timezone.utc)
    current_season_start = now.year if now.month >= 7 else now.year - 1
    if season_start >= current_season_start:
        return ACTIVE_SEASON_CACHE_SECONDS
    return COMPLETED_SEASON_CACHE_SECONDS


CACHE = PersistentCache(CACHE_PATH)
atexit.register(CACHE.close)


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "calculating"
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class ProgressBar:
    def __init__(self, label: str, total: Optional[int] = None, width: int = 24):
        self.label = label
        self.total = total
        self.width = width
        self.started_at = time.monotonic()
        self.last_rendered_at = 0.0
        self.last_line_length = 0
        self.completed = 0
        self.is_terminal = getattr(sys.stdout, "isatty", lambda: False)()

    def update(self, completed: int, detail: str = "", force: bool = False) -> None:
        self.completed = max(0, completed)
        completed = self.completed
        now = time.monotonic()
        interval = 0.25 if self.is_terminal else 2.0
        if not force and now - self.last_rendered_at < interval:
            return

        elapsed = now - self.started_at
        if self.total is None:
            indicator = "|/-\\"[completed % 4]
            status = f"{indicator} {completed} pages"
            eta = "unknown"
        else:
            completed = min(completed, self.total)
            fraction = completed / self.total if self.total else 1.0
            filled = int(self.width * fraction)
            status = f"[{'#' * filled}{'-' * (self.width - filled)}] {completed}/{self.total} ({fraction:.0%})"
            eta = _format_duration(elapsed / completed * (self.total - completed)) if completed else "calculating"

        suffix = f" | {detail}" if detail else ""
        line = f"{self.label}: {status} | elapsed {_format_duration(elapsed)} | ETA {eta}{suffix}"
        if self.is_terminal:
            padding = " " * max(0, self.last_line_length - len(line))
            print(f"\r{line}{padding}", end="", flush=True)
            self.last_line_length = len(line)
        else:
            print(line, flush=True)
        self.last_rendered_at = now

    def finish(self, detail: str) -> None:
        if self.total is None:
            self.update(self.completed, detail, force=True)
        else:
            self.update(self.total, detail, force=True)
        if self.is_terminal:
            print()


# Team name normalization: Kalshi name / code -> football-data.co.uk canonical name
TEAM_ALIASES = {
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton": "Brighton",
    "brighton & hove albion": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry": "Coventry",
    "coventry city": "Coventry",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull": "Hull",
    "hull city": "Hull",
    "ipswich": "Ipswich",
    "ipswich town": "Ipswich",
    "leeds": "Leeds",
    "leeds united": "Leeds",
    "leicester": "Leicester",
    "leicester city": "Leicester",
    "liverpool": "Liverpool",
    "luton": "Luton",
    "luton town": "Luton",
    "manchester city": "Man City",
    "man city": "Man City",
    "manchester united": "Man United",
    "man united": "Man United",
    "man utd": "Man United",
    "newcastle": "Newcastle",
    "newcastle united": "Newcastle",
    "nottingham": "Nott'm Forest",
    "nottingham forest": "Nott'm Forest",
    "nott'm forest": "Nott'm Forest",
    "sheffield united": "Sheffield United",
    "sheffield utd": "Sheffield United",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "tottenham": "Tottenham",
    "tottenham hotspur": "Tottenham",
    "spurs": "Tottenham",
    "west ham": "West Ham",
    "west ham united": "West Ham",
    "wolves": "Wolves",
    "wolverhampton": "Wolves",
    "wolverhampton wanderers": "Wolves",
}


def normalize_team(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    return TEAM_ALIASES.get(cleaned, raw.strip())


def kalshi_taker_fee(price: float) -> float:
    """
    Approximate Kalshi standard taker fee per $1 contract:
    ceil(0.07 * P * (1 - P) * 100) / 100
    """
    if price <= 0.0 or price >= 1.0:
        return 0.0
    return math.ceil(0.07 * price * (1.0 - price) * 100.0) / 100.0


# ==============================================================================
# 1. PUBLIC SOCCER DATA LOADER (football-data.co.uk)
# ==============================================================================

def _normalized_column_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _merge_local_xg_data(matches: pd.DataFrame) -> pd.DataFrame:
    """Merge a user-provided xG CSV by match date and normalized team names."""
    matches = matches.drop(columns=["home_xg", "away_xg"], errors="ignore").copy()
    if not XG_DATA_PATH.exists():
        matches["home_xg"] = np.nan
        matches["away_xg"] = np.nan
        print(
            f"[xG] Optional file not found at {XG_DATA_PATH}; "
            "using actual goals only. Add a CSV with date, home_team, away_team, "
            "home_xg, away_xg columns to enable the 70/30 blend."
        )
        return matches

    xg_source = pd.read_csv(XG_DATA_PATH)
    available_columns = {_normalized_column_name(column): column for column in xg_source.columns}
    aliases = {
        "date": ("date", "datetime", "matchdate"),
        "home_team": ("hometeam", "home", "teamhome"),
        "away_team": ("awayteam", "away", "teamaway"),
        "home_xg": ("homexg", "xghome", "hxg", "xg"),
        "away_xg": ("awayxg", "xgaway", "axg", "xg1"),
    }
    selected_columns = {}
    for field, names in aliases.items():
        selected = next((available_columns[name] for name in names if name in available_columns), None)
        if selected is None:
            expected = ", ".join(aliases)
            raise ValueError(
                f"xG file {XG_DATA_PATH} is missing a {field} column "
                f"(expected fields: {expected})."
            )
        selected_columns[field] = selected

    xg = pd.DataFrame({
        field: xg_source[column]
        for field, column in selected_columns.items()
    })
    xg["date"] = pd.to_datetime(xg["date"], errors="coerce", dayfirst=True, format="mixed", utc=True)
    xg["home_team"] = xg["home_team"].map(
        lambda value: normalize_team(str(value)) if pd.notna(value) else ""
    )
    xg["away_team"] = xg["away_team"].map(
        lambda value: normalize_team(str(value)) if pd.notna(value) else ""
    )
    xg["home_xg"] = pd.to_numeric(xg["home_xg"], errors="coerce")
    xg["away_xg"] = pd.to_numeric(xg["away_xg"], errors="coerce")
    valid = (
        xg["date"].notna()
        & xg["home_xg"].notna()
        & xg["away_xg"].notna()
        & xg["home_team"].ne("")
        & xg["away_team"].ne("")
        & (xg["home_xg"] >= 0)
        & (xg["away_xg"] >= 0)
    )
    ignored_rows = int((~valid).sum())
    xg = xg.loc[valid].copy()
    xg["_fixture_day"] = xg["date"].dt.strftime("%Y-%m-%d")
    matches["_fixture_day"] = matches["date"].dt.strftime("%Y-%m-%d")
    xg["_home_key"] = xg["home_team"].str.casefold()
    xg["_away_key"] = xg["away_team"].str.casefold()
    matches["_home_key"] = matches["home_team"].str.casefold()
    matches["_away_key"] = matches["away_team"].str.casefold()

    key_columns = ["_fixture_day", "_home_key", "_away_key"]
    if xg.duplicated(key_columns).any():
        raise ValueError(f"xG file {XG_DATA_PATH} contains duplicate fixture rows.")

    merged = matches.merge(
        xg[key_columns + ["home_xg", "away_xg"]],
        on=key_columns,
        how="left",
        validate="one_to_one",
    )
    matched = merged["home_xg"].notna() & merged["away_xg"].notna()
    print(
        f"[xG] Matched xG for {int(matched.sum())}/{len(merged)} EPL matches "
        f"from {XG_DATA_PATH.name}; {ignored_rows} invalid source rows ignored."
    )
    return merged.drop(columns=key_columns)


def load_epl_matches(seasons: List[str]) -> pd.DataFrame:
    frames = []
    load_errors = []
    cached_seasons = 0
    downloaded_seasons = 0
    headers = {"User-Agent": "Mozilla/5.0"}
    progress = ProgressBar("Soccer data", total=len(seasons))
    for index, code in enumerate(seasons, start=1):
        progress.update(index - 1, f"downloading season {code}")
        detail = f"season {code} skipped"
        url = f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
        cache_key = _cache_key("football-data-season", {"url": url})
        try:
            csv_text = CACHE.get(cache_key, _season_cache_ttl(code))
            source = "cache"
            if csv_text is None:
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code != 200:
                    detail = f"season {code} skipped (HTTP {resp.status_code})"
                    load_errors.append(f"[Soccer Data] Skipping season {code} (HTTP {resp.status_code})")
                    continue
                csv_text = resp.text
                source = "download"
            from io import StringIO
            df = pd.read_csv(StringIO(csv_text))
            required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
            if not required.issubset(df.columns):
                detail = f"season {code} skipped (required columns missing)"
                continue
            if source == "download":
                CACHE.set(cache_key, csv_text)
            df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            df["date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", utc=True)
            if "Time" in df.columns:
                # football-data kickoff times are UK local times; localize before converting for DST.
                local_kickoff = pd.to_datetime(
                    df["Date"].astype(str).str.strip()
                    + " "
                    + df["Time"].fillna("").astype(str).str.strip(),
                    dayfirst=True,
                    format="mixed",
                    errors="coerce",
                )
                df["kickoff_dt"] = (
                    local_kickoff.dt.tz_localize(
                        "Europe/London",
                        ambiguous="NaT",
                        nonexistent="NaT",
                    )
                    .dt.tz_convert("UTC")
                )
            else:
                df["kickoff_dt"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
            df["home_team"] = df["HomeTeam"].astype(str).apply(normalize_team)
            df["away_team"] = df["AwayTeam"].astype(str).apply(normalize_team)
            df["home_goals"] = df["FTHG"].astype(int)
            df["away_goals"] = df["FTAG"].astype(int)
            df["result"] = df["FTR"].astype(str)  # 'H', 'D', or 'A'
            frames.append(df[[
                "date",
                "kickoff_dt",
                "home_team",
                "away_team",
                "home_goals",
                "away_goals",
                "result",
            ]])
            if source == "cache":
                cached_seasons += 1
            else:
                downloaded_seasons += 1
            detail = f"season {code} loaded ({len(df)} matches; {source})"
        except Exception as exc:
            detail = f"season {code} failed"
            load_errors.append(f"[Soccer Data] Error loading {code}: {exc}")
        finally:
            progress.update(index, detail)

    progress.finish(
        f"{len(frames)}/{len(seasons)} seasons loaded; {cached_seasons} cached, {downloaded_seasons} downloaded"
    )
    for error in load_errors:
        print(error)

    if not frames:
        raise RuntimeError("No historical EPL match data could be loaded.")

    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values("date").drop_duplicates(subset=["date", "home_team", "away_team"]).reset_index(drop=True)
    kickoff_count = int(matches["kickoff_dt"].notna().sum())
    print(f"[Soccer Data] Kickoff timestamps available for {kickoff_count}/{len(matches)} matches.")
    return _merge_local_xg_data(matches)


# ==============================================================================
# 2. KALSHI PUBLIC REST API CLIENT (V2 FIXED-POINT + HISTORICAL FALLBACK)
# ==============================================================================

class KalshiPublicClient:
    def __init__(self, base_url: str = KALSHI_BASE):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.last_request_cached = False

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        query = params or {}
        cache_ttl = None
        if path == "/historical/markets":
            cache_ttl = MARKET_LIST_CACHE_SECONDS
        elif path == "/markets" and query.get("status") == "settled":
            cache_ttl = SETTLED_MARKET_CACHE_SECONDS
        elif path.endswith("/candlesticks") and query.get("end_ts") is not None:
            if int(query["end_ts"]) < time.time():
                cache_ttl = PAST_CANDLE_CACHE_SECONDS

        cache_key = _cache_key(
            "kalshi-get",
            {"base_url": self.base_url.rstrip("/"), "path": path, "params": query},
        )
        if cache_ttl is not None:
            cached = CACHE.get(cache_key, cache_ttl)
            if cached is not None:
                self.last_request_cached = True
                return cached

        self.last_request_cached = False
        url = f"{self.base_url}{path}"
        for attempt in range(3):
            resp = self.session.get(url, params=query, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            if cache_ttl is not None:
                CACHE.set(cache_key, data)
            return data
        raise RuntimeError(f"Rate limited repeatedly on {path}")

    def get_markets(self, series_ticker: str, status: Optional[str] = None, historical: bool = False) -> List[dict]:
        """Paginates through live /markets or archived /historical/markets."""
        path = "/historical/markets" if historical else "/markets"
        cursor = ""
        all_markets: List[dict] = []
        page_count = 0
        market_type = "archived" if historical else (status or "live")
        progress = ProgressBar(f"Kalshi {market_type} markets")
        try:
            while True:
                progress.update(page_count, f"requesting page {page_count + 1}")
                params = {
                    "series_ticker": series_ticker,
                    "limit": 1000,
                }
                if not historical:
                    params["mve_filter"] = "exclude"  # Exclude parlay/combo multivariate contracts
                if status and not historical:
                    params["status"] = status
                if cursor:
                    params["cursor"] = cursor

                data = self._get(path, params=params)
                batch = data.get("markets", [])
                all_markets.extend(batch)
                page_count += 1
                progress.update(page_count, f"{len(all_markets)} markets received")
                cursor = data.get("cursor", "")
                if not cursor or not batch:
                    break
                time.sleep(0.15)
        except Exception:
            progress.finish("request failed")
            raise
        progress.finish(f"{len(all_markets)} markets fetched")
        return all_markets

    def get_pre_match_ask(
        self,
        ticker: str,
        series_ticker: str,
        target_ts: int,
        is_historical: bool = False,
    ) -> Optional[float]:
        return self.get_pre_match_prices(
            ticker=ticker,
            series_ticker=series_ticker,
            target_ts=target_ts,
            is_historical=is_historical,
        )[0]

    @staticmethod
    def _first_valid_price(
        price_obj: Any,
        keys: tuple[str, ...],
        complement: bool = False,
    ) -> Optional[float]:
        if not isinstance(price_obj, dict):
            return None
        for key in keys:
            raw = price_obj.get(key)
            if raw is None or raw == "":
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if complement:
                value = round(1.0 - value, 4)
            if 0.01 <= value <= 0.99:
                return value
        return None

    def get_pre_match_prices(
        self,
        ticker: str,
        series_ticker: str,
        target_ts: int,
        is_historical: bool = False,
    ) -> tuple[Optional[float], Optional[float]]:
        """
        Fetch hourly candlesticks and return YES/NO ask quotes in dollars.
        Supports both live (*_dollars) and historical (close/high) schemas.
        """
        start_ts = target_ts - 6 * 3600
        end_ts = target_ts
        params = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "period_interval": 60,  # 60-minute candlesticks
        }

        candles = []
        try:
            if is_historical:
                data = self._get(f"/historical/markets/{ticker}/candlesticks", params=params)
            else:
                data = self._get(f"/series/{series_ticker}/markets/{ticker}/candlesticks", params=params)
            candles = data.get("candlesticks", [])
        except requests.HTTPError:
            # Fallback to historical endpoint if market crossed Kalshi's archive cutoff
            if not is_historical:
                try:
                    data = self._get(f"/historical/markets/{ticker}/candlesticks", params=params)
                    candles = data.get("candlesticks", [])
                except Exception:
                    return None, None

        if not candles:
            return None, None

        ask_keys = ("close_dollars", "close", "high_dollars", "high")
        bid_keys = ("close_dollars", "close")
        yes_ask = None
        no_ask = None
        for candle in reversed(candles):
            if yes_ask is None:
                yes_ask = self._first_valid_price(candle.get("yes_ask"), ask_keys)
                if yes_ask is None:
                    yes_ask = self._first_valid_price(candle.get("no_bid"), bid_keys, complement=True)

            if no_ask is None:
                no_ask = self._first_valid_price(candle.get("no_ask"), ask_keys)
                if no_ask is None:
                    no_ask = self._first_valid_price(candle.get("yes_bid"), bid_keys, complement=True)

            if yes_ask is not None and no_ask is not None:
                break

        return yes_ask, no_ask


# ==============================================================================
# 3. DIXON-COLES TIME-DECAYED POISSON MODEL
# ==============================================================================

@dataclass
class DixonColesParams:
    attack: Dict[str, float]
    defense: Dict[str, float]
    home_adv: float
    rho: float


class DixonColesModel:
    """
    Time-decayed Dixon-Coles bivariate Poisson model.
    Models expected goals:
      lambda_home = exp(attack[home] + defense[away] + home_adv)
      mu_away     = exp(attack[away] + defense[home])
    With low-score correlation adjustment tau(x, y, lambda, mu, rho).
    """

    def __init__(
        self,
        half_life_days: float = HALF_LIFE_DAYS,
        max_goals: int = MAX_GOALS,
        xg_blend_weight: float = XG_BLEND_WEIGHT,
    ):
        self.half_life_days = half_life_days
        self.max_goals = max_goals
        self.xg_blend_weight = xg_blend_weight
        self.params: Optional[DixonColesParams] = None

    @staticmethod
    def _tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
        tau = np.ones_like(lam, dtype=float)
        mask_00 = (x == 0) & (y == 0)
        mask_10 = (x == 1) & (y == 0)
        mask_01 = (x == 0) & (y == 1)
        mask_11 = (x == 1) & (y == 1)

        tau[mask_00] = 1.0 - lam[mask_00] * mu[mask_00] * rho
        tau[mask_10] = 1.0 + mu[mask_10] * rho
        tau[mask_01] = 1.0 + lam[mask_01] * rho
        tau[mask_11] = 1.0 - rho
        return np.clip(tau, 1e-6, None)

    def _blended_goal_counts(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        actual_home = df["home_goals"].to_numpy(dtype=float)
        actual_away = df["away_goals"].to_numpy(dtype=float)
        if self.xg_blend_weight <= 0.0 or "home_xg" not in df.columns or "away_xg" not in df.columns:
            return actual_home, actual_away, actual_home, actual_away

        xg_home = pd.to_numeric(df["home_xg"], errors="coerce").to_numpy(dtype=float)
        xg_away = pd.to_numeric(df["away_xg"], errors="coerce").to_numpy(dtype=float)
        has_complete_xg = (
            np.isfinite(xg_home)
            & np.isfinite(xg_away)
            & (xg_home >= 0)
            & (xg_away >= 0)
        )
        fitted_home = np.where(
            has_complete_xg,
            self.xg_blend_weight * xg_home + (1.0 - self.xg_blend_weight) * actual_home,
            actual_home,
        )
        fitted_away = np.where(
            has_complete_xg,
            self.xg_blend_weight * xg_away + (1.0 - self.xg_blend_weight) * actual_away,
            actual_away,
        )
        return actual_home, actual_away, fitted_home, fitted_away

    def _fit_cache_key(self, df: pd.DataFrame, as_of_date: pd.Timestamp) -> str:
        fit_source = (
            inspect.getsource(type(self).fit)
            + inspect.getsource(type(self)._tau)
            + inspect.getsource(type(self)._blended_goal_counts)
        )
        hash_columns = ["date", "home_team", "away_team", "home_goals", "away_goals"]
        hash_columns.extend(column for column in ("home_xg", "away_xg") if column in df.columns)
        data_hash = hashlib.sha256(
            pd.util.hash_pandas_object(
                df[hash_columns],
                index=False,
            ).values.tobytes()
        ).hexdigest()
        return _cache_key(
            "dixon-coles-fit",
            {
                "data_hash": data_hash,
                "as_of_date": as_of_date.isoformat(),
                "half_life_days": self.half_life_days,
                "max_goals": self.max_goals,
                "ridge_strength": RIDGE_STRENGTH,
                "xg_blend_weight": self.xg_blend_weight,
                "fit_source": hashlib.sha256(fit_source.encode("utf-8")).hexdigest(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
            },
        )

    def fit(self, df: pd.DataFrame, as_of_date: pd.Timestamp, use_cache: bool = True) -> None:
        teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
        cache_key = self._fit_cache_key(df, as_of_date) if use_cache else None
        cached_params = CACHE.get(cache_key) if cache_key is not None else None
        if isinstance(cached_params, dict):
            try:
                attack = {team: float(value) for team, value in cached_params["attack"].items()}
                defense = {team: float(value) for team, value in cached_params["defense"].items()}
                home_adv = float(cached_params["home_adv"])
                rho = float(cached_params["rho"])
                valid = (
                    set(attack) == set(teams)
                    and set(defense) == set(teams)
                    and all(math.isfinite(value) for value in attack.values())
                    and all(math.isfinite(value) for value in defense.values())
                    and math.isfinite(home_adv)
                    and math.isfinite(rho)
                )
                if valid:
                    self.params = DixonColesParams(attack, defense, home_adv, rho)
                    return
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
            print("[Cache] Ignoring invalid cached Dixon-Coles fit.")

        n_teams = len(teams)
        team_idx = {t: i for i, t in enumerate(teams)}

        h_idx = df["home_team"].map(team_idx).values
        a_idx = df["away_team"].map(team_idx).values
        actual_x, actual_y, x, y = self._blended_goal_counts(df)

        # Exponential time decay weights based strictly on days prior to as_of_date
        days_ago = np.maximum(0.0, (as_of_date - df["date"]).dt.total_seconds().values / 86400.0)
        weights = np.exp(-np.log(2.0) * days_ago / self.half_life_days)

        # Initial guess: [attacks (N), defenses (N), home_adv (1), rho (1)]
        x0 = np.zeros(2 * n_teams + 2)
        x0[-2] = 0.25   # initial home advantage
        x0[-1] = -0.05  # initial low-score correlation rho

        def neg_log_likelihood(theta: np.ndarray) -> float:
            att = theta[:n_teams]
            dfn = theta[n_teams : 2 * n_teams]
            h_adv = theta[-2]
            rho = theta[-1]

            lam = np.exp(att[h_idx] + dfn[a_idx] + h_adv)
            mu = np.exp(att[a_idx] + dfn[h_idx])

            # Dixon-Coles tau is defined on discrete results; blended xG only changes Poisson counts.
            tau_vals = self._tau(actual_x, actual_y, lam, mu, rho)
            ll = weights * (
                np.log(tau_vals)
                + x * np.log(lam) - lam
                + y * np.log(mu) - mu
            )
            # Identifiability penalty: keep average attack rating near 0
            penalty = RIDGE_STRENGTH * (np.sum(att ** 2) + np.sum(dfn ** 2))
            penalty += 10.0 * (np.mean(att) ** 2)
            return -np.sum(ll) + penalty

        bounds = [(-2.5, 2.5)] * (2 * n_teams) + [(-0.5, 1.0), (-0.35, 0.35)]
        res = minimize(
            neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500},
        )
        if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise RuntimeError(f"Dixon-Coles optimization failed: {res.message}")

        theta = res.x
        self.params = DixonColesParams(
            attack={t: float(theta[i]) for i, t in enumerate(teams)},
            defense={t: float(theta[n_teams + i]) for i, t in enumerate(teams)},
            home_adv=float(theta[-2]),
            rho=float(theta[-1]),
        )
        if cache_key is not None:
            CACHE.set(
                cache_key,
                {
                    "attack": self.params.attack,
                    "defense": self.params.defense,
                    "home_adv": self.params.home_adv,
                    "rho": self.params.rho,
                },
            )

    def _score_probability_matrix(self, home_team: str, away_team: str) -> Optional[np.ndarray]:
        if self.params is None:
            return None
        if home_team not in self.params.attack or away_team not in self.params.attack:
            return None

        lam = math.exp(self.params.attack[home_team] + self.params.defense[away_team] + self.params.home_adv)
        mu = math.exp(self.params.attack[away_team] + self.params.defense[home_team])

        goals = np.arange(self.max_goals + 1)
        p_h = poisson.pmf(goals, lam)
        p_a = poisson.pmf(goals, mu)
        mat = np.outer(p_h, p_a)

        # Apply Dixon-Coles low-score adjustments
        rho = self.params.rho
        mat[0, 0] *= max(1e-6, 1.0 - lam * mu * rho)
        mat[1, 0] *= max(1e-6, 1.0 + mu * rho)
        mat[0, 1] *= max(1e-6, 1.0 + lam * rho)
        mat[1, 1] *= max(1e-6, 1.0 - rho)
        mat /= mat.sum()
        return mat

    def predict_1x2(self, home_team: str, away_team: str) -> Optional[Dict[str, float]]:
        mat = self._score_probability_matrix(home_team, away_team)
        if mat is None:
            return None
        p_home = float(np.tril(mat, -1).sum())
        p_draw = float(np.trace(mat))
        p_away = float(np.triu(mat, 1).sum())
        return {"HOME": p_home, "DRAW": p_draw, "AWAY": p_away}

    def predict_goal_totals_2_5(self, home_team: str, away_team: str) -> Optional[Dict[str, float]]:
        mat = self._score_probability_matrix(home_team, away_team)
        if mat is None:
            return None
        goals = np.arange(self.max_goals + 1)
        over_mask = goals[:, None] + goals[None, :] > 2.5
        p_over = float(mat[over_mask].sum())
        return {"OVER_2.5": p_over, "UNDER_2.5": 1.0 - p_over}

# ==============================================================================
# 4. EVENT PARSER & WALK-FORWARD BACKTEST ENGINE
# ==============================================================================

def parse_kalshi_epl_market(m: dict) -> Optional[dict]:
    """
    Parses a KXEPLGAME market into match and contract outcome info.
    """
    title = m.get("title", "")
    yes_sub = m.get("yes_sub_title", "")
    ticker = m.get("ticker", "")
    event_ticker = m.get("event_ticker", "")

    # Extract "Team A vs. Team B" or "Team A vs Team B"
    match_teams = re.search(r"([A-Za-z0-9\s&'.-]+?)\s+vs\.?\s+([A-Za-z0-9\s&'.-]+?)(?:\s*:|\s+Winner|\s*$)", title, re.I)
    if not match_teams:
        match_teams = re.search(
            r"(?:\bwins?\s+the\s+|\bresult\s+of\s+the\s+)"
            r"([A-Za-z0-9\s&'.-]+?)\s+vs\.?\s+([A-Za-z0-9\s&'.-]+?)"
            r"\s+professional EPL soccer game\b",
            m.get("rules_primary", ""),
            re.I,
        )
    if not match_teams:
        return None

    home_raw, away_raw = match_teams.group(1), match_teams.group(2)
    home_team = normalize_team(home_raw)
    away_team = normalize_team(away_raw)

    # Determine which side this binary YES contract represents
    sub_clean = yes_sub.strip().lower()
    ticker_suffix = ticker.split("-")[-1].upper()

    if "tie" in sub_clean or "draw" in sub_clean or ticker_suffix == "TIE":
        side = "DRAW"
    elif normalize_team(yes_sub) == home_team:
        side = "HOME"
    elif normalize_team(yes_sub) == away_team:
        side = "AWAY"
    else:
        return None

    # Parse expected expiration / close timestamp
    close_str = m.get("expected_expiration_time") or m.get("close_time")
    if not close_str:
        return None
    close_dt = pd.to_datetime(close_str, utc=True)

    return {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "home_team": home_team,
        "away_team": away_team,
        "side": side,
        "close_dt": close_dt,
        "status": m.get("status", ""),
        "result": m.get("result", ""),  # 'yes' or 'no' for settled markets
        "yes_ask_dollars": m.get("yes_ask_dollars"),
    }


def parse_kalshi_goal_total_market(m: dict) -> Optional[dict]:
    """Parse the KXEPLTOTAL Over 2.5 contract for an EPL fixture."""
    title = str(m.get("title", ""))
    yes_sub = str(m.get("yes_sub_title", ""))
    rules = str(m.get("rules_primary", ""))
    description = " ".join((title, yes_sub, rules))
    threshold_match = re.search(r"\bover\s+(\d+(?:\.\d+)?)\s+goals?\b", description, re.I)
    if not threshold_match or not math.isclose(float(threshold_match.group(1)), 2.5):
        return None

    match_vs = re.search(
        r"\b(?:scored\s+in|in)\s+the\s+(.+?)\s+vs\.?\s+(.+?)\s+(?:professional\s+)?EPL\s+soccer\s+(?:game|match)\b",
        rules,
        re.I,
    )
    if match_vs:
        home_team = normalize_team(match_vs.group(1))
        away_team = normalize_team(match_vs.group(2))
    else:
        match_at = re.search(
            r"\b(?:scored\s+in|in)\s+the\s+(.+?)\s+at\s+(.+?)\s+(?:professional\s+)?EPL\s+soccer\s+(?:game|match)\b",
            rules,
            re.I,
        )
        if not match_at:
            return None
        away_team = normalize_team(match_at.group(1))
        home_team = normalize_team(match_at.group(2))

    close_str = m.get("expected_expiration_time") or m.get("close_time")
    if not close_str:
        return None
    return {
        "ticker": m.get("ticker", ""),
        "event_ticker": m.get("event_ticker", ""),
        "home_team": home_team,
        "away_team": away_team,
        "close_dt": pd.to_datetime(close_str, utc=True),
        "result": m.get("result", ""),
        "yes_ask_dollars": m.get("yes_ask_dollars"),
        "no_ask_dollars": m.get("no_ask_dollars"),
    }


def match_kalshi_to_actual_fixture(
    parsed_market: dict,
    epl_df: pd.DataFrame,
) -> Optional[pd.Series]:
    """Links a Kalshi contract to the exact historical match within +/- 4 days."""
    window_start = parsed_market["close_dt"] - timedelta(days=4)
    window_end = parsed_market["close_dt"] + timedelta(days=4)

    candidates = epl_df[
        (epl_df["date"] >= window_start)
        & (epl_df["date"] <= window_end)
        & (epl_df["home_team"] == parsed_market["home_team"])
        & (epl_df["away_team"] == parsed_market["away_team"])
    ]
    if candidates.empty:
        return None
    return candidates.iloc[0]


def _has_min_team_history(train_df: pd.DataFrame, home_team: str, away_team: str) -> bool:
    appearances = train_df["home_team"].value_counts().add(
        train_df["away_team"].value_counts(),
        fill_value=0,
    )
    return all(
        appearances.get(team, 0) >= MIN_TEAM_MATCHES
        for team in {home_team, away_team}
    )


def _backtest_entry_time(
    kickoff_dt: Any,
    close_dt: pd.Timestamp,
) -> tuple[pd.Timestamp, str]:
    if pd.notna(kickoff_dt):
        return kickoff_dt - timedelta(hours=ENTRY_HOURS_BEFORE), "kickoff_minus_2h"
    return (
        close_dt - timedelta(hours=FALLBACK_ENTRY_HOURS_BEFORE_CLOSE),
        "close_minus_12h_fallback",
    )


def _market_midpoint_probability(
    yes_ask: Optional[float],
    no_ask: Optional[float],
) -> Optional[float]:
    if yes_ask is None or no_ask is None:
        return None
    yes_bid = 1.0 - no_ask
    if not (0.0 <= yes_bid <= 1.0 and 0.0 <= yes_ask <= 1.0):
        return None
    return (yes_bid + yes_ask) / 2.0


def _binary_log_loss(prob: float, outcome: int, eps: float = 1e-6) -> float:
    p = min(max(float(prob), eps), 1.0 - eps)
    return -(outcome * math.log(p) + (1 - outcome) * math.log(1.0 - p))


def run_walk_forward_backtest(
    epl_df: pd.DataFrame,
    client: KalshiPublicClient,
    xg_blend_weight: float = XG_BLEND_WEIGHT,
) -> pd.DataFrame:
    print("\n[Kalshi API] Fetching settled & archived KXEPLGAME markets...")
    live_settled = client.get_markets(SERIES_TICKER, status="settled", historical=False)
    arch_settled = client.get_markets(SERIES_TICKER, historical=True)

    raw_markets = []
    seen_tickers = set()
    for m in live_settled:
        if m["ticker"] not in seen_tickers:
            m["_is_hist"] = False
            raw_markets.append(m)
            seen_tickers.add(m["ticker"])
    for m in arch_settled:
        if m["ticker"] not in seen_tickers and m.get("result") in ("yes", "no"):
            m["_is_hist"] = True
            raw_markets.append(m)
            seen_tickers.add(m["ticker"])

    print(f"[Kalshi API] Retrieved {len(raw_markets)} total settled markets.")

    parsed_rows = []
    matching_progress = ProgressBar("Matching markets", total=len(raw_markets))
    for index, m in enumerate(raw_markets, start=1):
        matching_progress.update(index - 1, f"next market {m.get('ticker', '')}")
        parsed = parse_kalshi_epl_market(m)
        if not parsed or parsed["result"] not in ("yes", "no"):
            continue
        fixture = match_kalshi_to_actual_fixture(parsed, epl_df)
        if fixture is None:
            continue
        parsed["match_date"] = fixture["date"]
        parsed["kickoff_dt"] = fixture.get("kickoff_dt", pd.NaT)
        parsed["is_hist"] = m["_is_hist"]
        parsed_rows.append(parsed)
    matching_progress.finish(f"{len(raw_markets)} markets checked")

    if not parsed_rows:
        print("[Backtest] No overlapping settled Kalshi EPL markets matched to CSV fixtures.")
        return pd.DataFrame()

    bt_df = pd.DataFrame(parsed_rows).sort_values("match_date").reset_index(drop=True)
    print(f"[Backtest] Matched {len(bt_df)} Kalshi contracts across {bt_df['event_ticker'].nunique()} EPL matches.")

    model = DixonColesModel(
        half_life_days=HALF_LIFE_DAYS,
        max_goals=MAX_GOALS,
        xg_blend_weight=xg_blend_weight,
    )
    last_fit_date: Optional[pd.Timestamp] = None
    records = []
    insufficient_team_history = 0

    backtest_progress = ProgressBar("Walk-forward backtest", total=len(bt_df))
    for index, (_, row) in enumerate(bt_df.iterrows(), start=1):
        backtest_progress.update(index - 1, f"next contract {row['ticker']}")
        match_date: pd.Timestamp = row["match_date"]

        # STRICT NO-LOOKAHEAD FILTER: Only matches strictly BEFORE this match's date
        train_df = epl_df[epl_df["date"] < match_date]
        if len(train_df) < MIN_TRAIN_MATCHES:
            continue
        if not _has_min_team_history(train_df, row["home_team"], row["away_team"]):
            insufficient_team_history += 1
            continue

        # Refit model every 7 days of match progression (weekly walk-forward step)
        if last_fit_date is None or (match_date - last_fit_date).days >= 7:
            model.fit(train_df, as_of_date=match_date)
            last_fit_date = match_date

        probs = model.predict_1x2(row["home_team"], row["away_team"])
        if probs is None:
            continue

        p_model = probs[row["side"]]

        entry_dt, entry_time_source = _backtest_entry_time(row["kickoff_dt"], row["close_dt"])
        decision_ts = int(entry_dt.timestamp())
        yes_ask, no_ask = client.get_pre_match_prices(
            ticker=row["ticker"],
            series_ticker=SERIES_TICKER,
            target_ts=decision_ts,
            is_historical=row["is_hist"],
        )
        if not client.last_request_cached:
            time.sleep(0.08)

        if yes_ask is None:
            continue

        fee = kalshi_taker_fee(yes_ask)
        edge = p_model - yes_ask - fee
        outcome = 1 if row["result"] == "yes" else 0
        brier = (p_model - outcome) ** 2
        log_loss = _binary_log_loss(p_model, outcome)
        market_midpoint = _market_midpoint_probability(yes_ask, no_ask)
        market_brier = (
            (market_midpoint - outcome) ** 2
            if market_midpoint is not None
            else np.nan
        )
        market_log_loss = (
            _binary_log_loss(market_midpoint, outcome)
            if market_midpoint is not None
            else np.nan
        )

        bet_placed = MIN_EDGE <= edge <= MAX_EDGE
        pnl = 0.0
        if bet_placed:
            contracts = STAKE_PER_BET / (yes_ask + fee)
            pnl = contracts * (1.0 if outcome == 1 else 0.0) - STAKE_PER_BET

        records.append({
            "match_date": match_date.strftime("%Y-%m-%d"),
            "kickoff_utc": row["kickoff_dt"].isoformat() if pd.notna(row["kickoff_dt"]) else "",
            "entry_time_utc": entry_dt.isoformat(),
            "entry_time_source": entry_time_source,
            "ticker": row["ticker"],
            "fixture": f"{row['home_team']} vs {row['away_team']}",
            "side": row["side"],
            "p_model": round(p_model, 4),
            "market_midpoint": round(market_midpoint, 4) if market_midpoint is not None else np.nan,
            "kalshi_ask": round(yes_ask, 4),
            "fee": round(fee, 4),
            "net_edge": round(edge, 4),
            "bet_placed": bet_placed,
            "outcome": outcome,
            "brier": round(brier, 4),
            "market_brier": round(market_brier, 4) if math.isfinite(market_brier) else np.nan,
            "log_loss": round(log_loss, 4),
            "market_log_loss": round(market_log_loss, 4) if math.isfinite(market_log_loss) else np.nan,
            "pnl": round(pnl, 2),
            "rejection_reason": (
                "edge above sanity cap" if edge > MAX_EDGE
                else "edge below minimum" if edge < MIN_EDGE
                else ""
            ),
        })

    backtest_progress.finish(f"{len(bt_df)} contracts processed")
    if insufficient_team_history:
        print(
            f"[Backtest] Skipped {insufficient_team_history} contracts because one or both teams "
            f"had fewer than {MIN_TEAM_MATCHES} prior EPL appearances."
        )
    return pd.DataFrame(records)


def run_goal_totals_backtest(
    epl_df: pd.DataFrame,
    client: KalshiPublicClient,
    xg_blend_weight: float = XG_BLEND_WEIGHT,
) -> pd.DataFrame:
    print("\n[Kalshi API] Fetching settled & archived KXEPLTOTAL markets...")
    live_settled = client.get_markets(TOTALS_SERIES_TICKER, status="settled", historical=False)
    archived = client.get_markets(TOTALS_SERIES_TICKER, historical=True)

    raw_markets = []
    seen_tickers = set()
    for markets, is_historical in ((live_settled, False), (archived, True)):
        for market in markets:
            ticker = market.get("ticker")
            if ticker and ticker not in seen_tickers and market.get("result") in ("yes", "no"):
                market["_is_hist"] = is_historical
                raw_markets.append(market)
                seen_tickers.add(ticker)

    parsed_rows = []
    matching_progress = ProgressBar("Matching totals markets", total=len(raw_markets))
    for index, market in enumerate(raw_markets, start=1):
        matching_progress.update(index - 1, f"next market {market.get('ticker', '')}")
        parsed = parse_kalshi_goal_total_market(market)
        if not parsed:
            continue
        fixture = match_kalshi_to_actual_fixture(parsed, epl_df)
        if fixture is None:
            continue
        parsed["match_date"] = fixture["date"]
        parsed["kickoff_dt"] = fixture.get("kickoff_dt", pd.NaT)
        parsed["is_hist"] = market["_is_hist"]
        parsed_rows.append(parsed)
    matching_progress.finish(f"{len(raw_markets)} markets checked")

    if not parsed_rows:
        print("[Backtest] No overlapping settled KXEPLTOTAL Over 2.5 markets matched to EPL fixtures.")
        return pd.DataFrame()

    bt_df = pd.DataFrame(parsed_rows).sort_values("match_date").reset_index(drop=True)
    print(
        f"[Backtest] Matched {len(bt_df)} Over 2.5 contracts "
        f"across {bt_df['event_ticker'].nunique()} EPL matches."
    )

    model = DixonColesModel(
        half_life_days=HALF_LIFE_DAYS,
        max_goals=MAX_GOALS,
        xg_blend_weight=xg_blend_weight,
    )
    last_fit_date: Optional[pd.Timestamp] = None
    records = []
    insufficient_team_history = 0
    backtest_progress = ProgressBar("Walk-forward totals backtest", total=len(bt_df))
    for index, (_, row) in enumerate(bt_df.iterrows(), start=1):
        backtest_progress.update(index - 1, f"next contract {row['ticker']}")
        match_date: pd.Timestamp = row["match_date"]
        train_df = epl_df[epl_df["date"] < match_date]
        if len(train_df) < MIN_TRAIN_MATCHES:
            continue
        if not _has_min_team_history(train_df, row["home_team"], row["away_team"]):
            insufficient_team_history += 1
            continue
        if last_fit_date is None or (match_date - last_fit_date).days >= 7:
            model.fit(train_df, as_of_date=match_date)
            last_fit_date = match_date

        probs = model.predict_goal_totals_2_5(row["home_team"], row["away_team"])
        if probs is None:
            continue
        entry_dt, entry_time_source = _backtest_entry_time(row["kickoff_dt"], row["close_dt"])
        decision_ts = int(entry_dt.timestamp())
        yes_ask, no_ask = client.get_pre_match_prices(
            ticker=row["ticker"],
            series_ticker=TOTALS_SERIES_TICKER,
            target_ts=decision_ts,
            is_historical=row["is_hist"],
        )
        if not client.last_request_cached:
            time.sleep(0.08)
        market_midpoint = _market_midpoint_probability(yes_ask, no_ask)

        for side, ask_price in (("OVER_2.5", yes_ask), ("UNDER_2.5", no_ask)):
            if ask_price is None:
                continue
            p_model = probs[side]
            fee = kalshi_taker_fee(ask_price)
            edge = p_model - ask_price - fee
            correct_result = "yes" if side == "OVER_2.5" else "no"
            outcome = int(row["result"] == correct_result)
            side_market_midpoint = (
                market_midpoint if side == "OVER_2.5"
                else 1.0 - market_midpoint if market_midpoint is not None
                else None
            )
            market_brier = (
                (side_market_midpoint - outcome) ** 2
                if side_market_midpoint is not None
                else np.nan
            )
            log_loss = _binary_log_loss(p_model, outcome)
            market_log_loss = (
                _binary_log_loss(side_market_midpoint, outcome)
                if side_market_midpoint is not None
                else np.nan
            )
            bet_placed = MIN_EDGE <= edge <= MAX_EDGE
            pnl = 0.0
            if bet_placed:
                contracts = STAKE_PER_BET / (ask_price + fee)
                pnl = contracts * outcome - STAKE_PER_BET

            records.append({
                "match_date": match_date.strftime("%Y-%m-%d"),
                "kickoff_utc": row["kickoff_dt"].isoformat() if pd.notna(row["kickoff_dt"]) else "",
                "entry_time_utc": entry_dt.isoformat(),
                "entry_time_source": entry_time_source,
                "ticker": row["ticker"],
                "fixture": f"{row['home_team']} vs {row['away_team']}",
                "side": side,
                "p_model": round(p_model, 4),
                "market_midpoint": (
                    round(side_market_midpoint, 4)
                    if side_market_midpoint is not None
                    else np.nan
                ),
                "kalshi_ask": round(ask_price, 4),
                "fee": round(fee, 4),
                "net_edge": round(edge, 4),
                "bet_placed": bet_placed,
                "outcome": outcome,
                "brier": round((p_model - outcome) ** 2, 4),
                "market_brier": round(market_brier, 4) if math.isfinite(market_brier) else np.nan,
                "log_loss": round(log_loss, 4),
                "market_log_loss": round(market_log_loss, 4) if math.isfinite(market_log_loss) else np.nan,
                "pnl": round(pnl, 2),
                "rejection_reason": (
                    "edge above sanity cap" if edge > MAX_EDGE
                    else "edge below minimum" if edge < MIN_EDGE
                    else ""
                ),
            })

    backtest_progress.finish(f"{len(bt_df)} contracts processed")
    if insufficient_team_history:
        print(
            f"[Backtest] Skipped {insufficient_team_history} totals contracts because one or both teams "
            f"had fewer than {MIN_TEAM_MATCHES} prior EPL appearances."
        )
    return pd.DataFrame(records)


# ==============================================================================
# 5. LIVE UPCOMING SIGNAL SCANNER
# ==============================================================================

def scan_upcoming_edges(
    epl_df: pd.DataFrame,
    client: KalshiPublicClient,
    xg_blend_weight: float = XG_BLEND_WEIGHT,
) -> None:
    print("\n[Live Scanner] Fitting model on all completed EPL matches up to today...")
    now_utc = pd.Timestamp.now(tz="UTC")
    model = DixonColesModel(
        half_life_days=HALF_LIFE_DAYS,
        max_goals=MAX_GOALS,
        xg_blend_weight=xg_blend_weight,
    )
    model.fit(epl_df, as_of_date=now_utc, use_cache=False)

    open_markets = client.get_markets(SERIES_TICKER, status="open", historical=False)
    signals = []

    scan_progress = ProgressBar("Scanning open markets", total=len(open_markets))
    for index, m in enumerate(open_markets, start=1):
        scan_progress.update(index - 1, f"next market {m.get('ticker', '')}")
        parsed = parse_kalshi_epl_market(m)
        if not parsed:
            continue
        ask_str = parsed.get("yes_ask_dollars")
        if not ask_str:
            continue
        ask_price = float(ask_str)
        if not (0.02 <= ask_price <= 0.98):
            continue

        probs = model.predict_1x2(parsed["home_team"], parsed["away_team"])
        if not probs:
            continue

        p_model = probs[parsed["side"]]
        fee = kalshi_taker_fee(ask_price)
        edge = p_model - ask_price - fee

        signals.append({
            "close_utc": parsed["close_dt"].strftime("%Y-%m-%d %H:%M"),
            "ticker": parsed["ticker"],
            "fixture": f"{parsed['home_team']} vs {parsed['away_team']}",
            "side": parsed["side"],
            "p_model": round(p_model, 3),
            "kalshi_ask": round(ask_price, 3),
            "net_edge": round(edge, 3),
            "signal": (
                "BUY YES" if MIN_EDGE <= edge <= MAX_EDGE
                else "PASS (edge above sanity cap)" if edge > MAX_EDGE
                else "PASS"
            ),
        })

    scan_progress.finish(f"{len(open_markets)} markets scanned")

    if not signals:
        print("[Live Scanner] No open KXEPLGAME contracts passed parsing, price, and model-team checks.")
    else:
        sig_df = pd.DataFrame(signals).sort_values("net_edge", ascending=False)
        print("\n=== UPCOMING KALSHI EPL MATCH-WINNER CONTRACT EVALUATIONS ===")
        print(sig_df.to_string(index=False))

    open_totals = client.get_markets(TOTALS_SERIES_TICKER, status="open", historical=False)
    totals_signals = []
    totals_progress = ProgressBar("Scanning Over 2.5 markets", total=len(open_totals))
    for index, market in enumerate(open_totals, start=1):
        totals_progress.update(index - 1, f"next market {market.get('ticker', '')}")
        parsed = parse_kalshi_goal_total_market(market)
        if not parsed:
            continue
        probs = model.predict_goal_totals_2_5(parsed["home_team"], parsed["away_team"])
        if probs is None:
            continue
        for side, quote_field in (("OVER_2.5", "yes_ask_dollars"), ("UNDER_2.5", "no_ask_dollars")):
            raw_ask = parsed.get(quote_field)
            if raw_ask is None:
                continue
            try:
                ask_price = float(raw_ask)
            except (TypeError, ValueError):
                continue
            if not (0.02 <= ask_price <= 0.98):
                continue
            edge = probs[side] - ask_price - kalshi_taker_fee(ask_price)
            totals_signals.append({
                "close_utc": parsed["close_dt"].strftime("%Y-%m-%d %H:%M"),
                "ticker": parsed["ticker"],
                "fixture": f"{parsed['home_team']} vs {parsed['away_team']}",
                "side": side,
                "p_model": round(probs[side], 3),
                "kalshi_ask": round(ask_price, 3),
                "net_edge": round(edge, 3),
                "signal": (
                    "BUY YES (Over)" if side == "OVER_2.5" and MIN_EDGE <= edge <= MAX_EDGE
                    else "BUY NO (Under)" if side == "UNDER_2.5" and MIN_EDGE <= edge <= MAX_EDGE
                    else "PASS (edge above sanity cap)" if edge > MAX_EDGE
                    else "PASS"
                ),
            })
    totals_progress.finish(f"{len(open_totals)} markets scanned")

    if not totals_signals:
        print("[Live Scanner] No open Over 2.5 markets had both a valid fixture and usable quote.")
    else:
        totals_df = pd.DataFrame(totals_signals).sort_values("net_edge", ascending=False)
        print("\n=== UPCOMING KALSHI EPL GOAL TOTALS EVALUATIONS ===")
        print(totals_df.to_string(index=False))


def print_backtest_summary(results_df: pd.DataFrame, label: str, output_path: str) -> None:
    if results_df.empty:
        print(f"\n[{label} Backtest] No priced contracts could be evaluated.")
        return

    results_df.to_csv(output_path, index=False)
    bets = results_df[results_df["bet_placed"]]
    print(f"\n=== WALK-FORWARD {label.upper()} BACKTEST SUMMARY ===")
    print(f"Total Evaluated Contracts : {len(results_df)}")
    print(f"Overall Model Brier Score : {results_df['brier'].mean():.4f} (lower is better)")
    market_brier = results_df["market_brier"].dropna()
    if not market_brier.empty:
        print(f"Market Midpoint Brier     : {market_brier.mean():.4f} (lower is better)")
    else:
        print("Market Midpoint Brier     : unavailable (two-sided quotes missing)")
    if "log_loss" in results_df.columns:
        print(f"Overall Model Log Loss    : {results_df['log_loss'].mean():.4f} (lower is better)")
        market_ll = results_df["market_log_loss"].dropna()
        if not market_ll.empty:
            print(f"Market Midpoint Log Loss  : {market_ll.mean():.4f} (lower is better)")
    print(
        f"Triggered +EV Bets        : {len(bets)} "
        f"(net edge {MIN_EDGE:.0%} to {MAX_EDGE:.0%})"
    )
    oversized_edges = int((results_df["net_edge"] > MAX_EDGE).sum())
    print(f"Rejected Oversized Edges  : {oversized_edges} (> {MAX_EDGE:.0%}; verify data/model)")
    if not bets.empty:
        total_staked = len(bets) * STAKE_PER_BET
        total_pnl = bets["pnl"].sum()
        win_rate = bets["outcome"].mean()
        roi = (total_pnl / total_staked) * 100.0
        print(f"Win Rate on Bets          : {win_rate:.1%}")
        print(f"Total Staked              : ${total_staked:,.2f}")
        print(f"Net Profit / Loss         : ${total_pnl:+,.2f}")
        print(f"Return on Investment (ROI): {roi:+.2f}%")
        print("\nRecent Simulated Trades:")
        print(bets.tail(10).to_string(index=False))
    print(f"\nSaved full trade-by-trade log to {output_path}")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    print("=== KALSHI SOCCER QUANTITATIVE MODEL & WALK-FORWARD BACKTESTER ===")
    epl_df = load_epl_matches(EPL_SEASONS)
    client = KalshiPublicClient()

    match_results = run_walk_forward_backtest(epl_df, client)
    totals_results = run_goal_totals_backtest(epl_df, client)
    print_backtest_summary(match_results, "match-winner", "backtest_results.csv")
    print_backtest_summary(totals_results, "goal-totals-over-under-2.5", "goal_totals_backtest_results.csv")

    scan_upcoming_edges(epl_df, client)
    if not CACHE.disabled:
        print(f"\n[Cache] {CACHE.hits} hits, {CACHE.misses} misses; stored at {CACHE_PATH}")


if __name__ == "__main__":
    main()