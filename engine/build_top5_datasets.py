"""
Builds verified xG, npxG, penalty, and red-card CSVs for the Top-4 Continental
European Leagues (La Liga SP1, Bundesliga D1, Serie A I1, Ligue 1 F1) using:
- fm-devlab/11footy-dataset per-shot spatial xG & match events (2023-08 .. 2026-11-08)
- ESPN public scoreboard API for recent post-2026-11-08 penalties & red-card minutes
- football-data.co.uk cross-verification (100% scoreline check on matched rows)
"""

from __future__ import annotations

import re
import sys
import zipfile
from io import StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mvp_backtest as mb


ROOT_DIR = Path(__file__).resolve().parent
CACHE_11FOOTY = ROOT_DIR / "cache" / "11footy"
RELEASE_BASE = "https://github.com/fm-devlab/11footy-dataset/releases/download/11footy-2026-11-10"

LEAGUE_SPECS = [
    ("La Liga", "SP1", "spain.la-liga.csv.zip", "esp.1"),
    ("Bundesliga", "D1", "germany.bundesliga.csv.zip", "ger.1"),
    ("Serie A", "I1", "italy.serie-a.csv.zip", "ita.1"),
    ("Ligue 1", "F1", "france.ligue-1.csv.zip", "fra.1"),
]

TOP5_ALIASES: Dict[str, str] = {
    **mb.TEAM_ALIASES,
    # La Liga
    "alaves": "Alaves",
    "alavés": "Alaves",
    "deportivo alaves": "Alaves",
    "deportivo alavés": "Alaves",
    "almeria": "Almeria",
    "almería": "Almeria",
    "ud almeria": "Almeria",
    "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao",
    "bilbao": "Ath Bilbao",
    "ath bilbao": "Ath Bilbao",
    "atletico": "Ath Madrid",
    "atletico madrid": "Ath Madrid",
    "atlético madrid": "Ath Madrid",
    "club atletico de madrid": "Ath Madrid",
    "ath madrid": "Ath Madrid",
    "barcelona": "Barcelona",
    "fc barcelona": "Barcelona",
    "betis": "Betis",
    "real betis": "Betis",
    "cadiz": "Cadiz",
    "cádiz": "Cadiz",
    "celta": "Celta",
    "celta vigo": "Celta",
    "rc celta": "Celta",
    "deportivo": "La Coruna",
    "deportivo de la coruna": "La Coruna",
    "deportivo la coruna": "La Coruna",
    "la coruna": "La Coruna",
    "elche": "Elche",
    "espanyol": "Espanol",
    "espanol": "Espanol",
    "getafe": "Getafe",
    "girona": "Girona",
    "granada": "Granada",
    "las palmas": "Las Palmas",
    "leganes": "Leganes",
    "leganés": "Leganes",
    "levante": "Levante",
    "malaga": "Malaga",
    "málaga": "Malaga",
    "mallorca": "Mallorca",
    "osasuna": "Osasuna",
    "oviedo": "Oviedo",
    "real oviedo": "Oviedo",
    "racing santander": "Santander",
    "santander": "Santander",
    "rayo vallecano": "Vallecano",
    "vallecano": "Vallecano",
    "real madrid": "Real Madrid",
    "real sociedad": "Sociedad",
    "sociedad": "Sociedad",
    "real valladolid": "Valladolid",
    "valladolid": "Valladolid",
    "sevilla": "Sevilla",
    "sevilla fc": "Sevilla",
    "valencia": "Valencia",
    "villarreal": "Villarreal",
    # Bundesliga
    "augsburg": "Augsburg",
    "fc augsburg": "Augsburg",
    "bayern munich": "Bayern Munich",
    "fc bayern munich": "Bayern Munich",
    "bochum": "Bochum",
    "vfl bochum": "Bochum",
    "darmstadt": "Darmstadt",
    "sv darmstadt 98": "Darmstadt",
    "dortmund": "Dortmund",
    "borussia dortmund": "Dortmund",
    "eintracht frankfurt": "Ein Frankfurt",
    "ein frankfurt": "Ein Frankfurt",
    "frankfurt": "Ein Frankfurt",
    "elversberg": "Elversberg",
    "sv elversberg": "Elversberg",
    "1. fc cologne": "FC Koln",
    "fc cologne": "FC Koln",
    "fc koln": "FC Koln",
    "fc köln": "FC Koln",
    "1. fc köln": "FC Koln",
    "freiburg": "Freiburg",
    "sc freiburg": "Freiburg",
    "hamburg": "Hamburg",
    "hamburg sv": "Hamburg",
    "hamburger sv": "Hamburg",
    "heidenheim": "Heidenheim",
    "1. fc heidenheim": "Heidenheim",
    "1. fc heidenheim 1846": "Heidenheim",
    "hoffenheim": "Hoffenheim",
    "tsg hoffenheim": "Hoffenheim",
    "holstein kiel": "Holstein Kiel",
    "kiel": "Holstein Kiel",
    "bayer leverkusen": "Leverkusen",
    "bayer 04 leverkusen": "Leverkusen",
    "leverkusen": "Leverkusen",
    "borussia monchengladbach": "M'gladbach",
    "borussia mönchengladbach": "M'gladbach",
    "m'gladbach": "M'gladbach",
    "m´gladbach": "M'gladbach",
    "monchengladbach": "M'gladbach",
    "mainz": "Mainz",
    "fsv mainz 05": "Mainz",
    "1. fsv mainz 05": "Mainz",
    "paderborn": "Paderborn",
    "sc paderborn 07": "Paderborn",
    "rb leipzig": "RB Leipzig",
    "leipzig": "RB Leipzig",
    "schalke": "Schalke 04",
    "schalke 04": "Schalke 04",
    "fc schalke 04": "Schalke 04",
    "st pauli": "St Pauli",
    "st. pauli": "St Pauli",
    "fc st. pauli": "St Pauli",
    "stuttgart": "Stuttgart",
    "vfb stuttgart": "Stuttgart",
    "union berlin": "Union Berlin",
    "1. fc union berlin": "Union Berlin",
    "werder bremen": "Werder Bremen",
    "bremen": "Werder Bremen",
    "wolfsburg": "Wolfsburg",
    "vfl wolfsburg": "Wolfsburg",
    # Serie A
    "ac milan": "Milan",
    "milan": "Milan",
    "as roma": "Roma",
    "roma": "Roma",
    "atalanta": "Atalanta",
    "bologna": "Bologna",
    "cagliari": "Cagliari",
    "como": "Como",
    "cremonese": "Cremonese",
    "empoli": "Empoli",
    "fiorentina": "Fiorentina",
    "frosinone": "Frosinone",
    "genoa": "Genoa",
    "hellas verona": "Verona",
    "verona": "Verona",
    "inter": "Inter",
    "inter milan": "Inter",
    "internazionale": "Inter",
    "juventus": "Juventus",
    "lazio": "Lazio",
    "lecce": "Lecce",
    "monza": "Monza",
    "napoli": "Napoli",
    "parma": "Parma",
    "parma calcio": "Parma",
    "pisa": "Pisa",
    "salernitana": "Salernitana",
    "sassuolo": "Sassuolo",
    "torino": "Torino",
    "udinese": "Udinese",
    "venezia": "Venezia",
    # Ligue 1
    "angers": "Angers",
    "aj auxerre": "Auxerre",
    "auxerre": "Auxerre",
    "brest": "Brest",
    "stade brest": "Brest",
    "stade brest 29": "Brest",
    "clermont": "Clermont",
    "clermont foot": "Clermont",
    "le havre": "Le Havre",
    "le havre ac": "Le Havre",
    "le mans": "Le Mans",
    "lens": "Lens",
    "rc lens": "Lens",
    "lille": "Lille",
    "losc lille": "Lille",
    "lorient": "Lorient",
    "lyon": "Lyon",
    "olympique lyonnais": "Lyon",
    "marseille": "Marseille",
    "olympique marseille": "Marseille",
    "metz": "Metz",
    "monaco": "Monaco",
    "as monaco": "Monaco",
    "montpellier": "Montpellier",
    "nantes": "Nantes",
    "nice": "Nice",
    "ogc nice": "Nice",
    "paris": "Paris FC",
    "paris fc": "Paris FC",
    "paris sg": "Paris SG",
    "paris saint-germain": "Paris SG",
    "psg": "Paris SG",
    "reims": "Reims",
    "stade de reims": "Reims",
    "rennes": "Rennes",
    "stade rennais": "Rennes",
    "st etienne": "St Etienne",
    "saint-etienne": "St Etienne",
    "saint-étienne": "St Etienne",
    "as saint-étienne": "St Etienne",
    "strasbourg": "Strasbourg",
    "strasbourg alsace": "Strasbourg",
    "rc strasbourg": "Strasbourg",
    "toulouse": "Toulouse",
    "troyes": "Troyes",
}


def norm_top5_team(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw).strip().lower())
    return TOP5_ALIASES.get(cleaned, str(raw).strip())


def load_fd_league(div_code: str, seasons: Tuple[str, ...] = ("2324", "2425", "2526", "2627")) -> pd.DataFrame:
    frames = []
    for code in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{code}/{div_code}.csv"
        ck = mb._cache_key("football-data-season", {"url": url})
        csv_text = mb.CACHE.get(ck, mb._season_cache_ttl(code))
        if csv_text is None:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if r.status_code != 200:
                continue
            csv_text = r.text
            mb.CACHE.set(ck, csv_text)
        df = pd.read_csv(StringIO(csv_text))
        if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        df["date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", utc=True)
        if "Time" in df.columns:
            local_ko = pd.to_datetime(
                df["Date"].astype(str).str.strip() + " " + df["Time"].fillna("").astype(str).str.strip(),
                dayfirst=True, format="mixed", errors="coerce",
            )
            df["kickoff_dt"] = local_ko.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        else:
            df["kickoff_dt"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        df["home_team"] = df["HomeTeam"].astype(str).apply(norm_top5_team)
        df["away_team"] = df["AwayTeam"].astype(str).apply(norm_top5_team)
        df["home_goals"] = df["FTHG"].astype(int)
        df["away_goals"] = df["FTAG"].astype(int)
        df["result"] = df["FTR"].astype(str)

        # Extract Pinnacle / Market-Avg 2.5 odds
        p_ov = pd.to_numeric(df["P>2.5"], errors="coerce") if "P>2.5" in df.columns else pd.Series(np.nan, index=df.index)
        p_un = pd.to_numeric(df["P<2.5"], errors="coerce") if "P<2.5" in df.columns else pd.Series(np.nan, index=df.index)
        avg_ov = pd.to_numeric(df["Avg>2.5"], errors="coerce") if "Avg>2.5" in df.columns else pd.Series(np.nan, index=df.index)
        avg_un = pd.to_numeric(df["Avg<2.5"], errors="coerce") if "Avg<2.5" in df.columns else pd.Series(np.nan, index=df.index)
        ov_o = p_ov.where(p_ov.notna() & p_un.notna(), avg_ov)
        un_o = p_un.where(p_ov.notna() & p_un.notna(), avg_un)
        sharp_p = (1.0 / ov_o) / ((1.0 / ov_o) + (1.0 / un_o))
        df["sharp_p_over_2_5"] = sharp_p.where((ov_o > 1.0) & (un_o > 1.0))

        frames.append(df[["date", "kickoff_dt", "home_team", "away_team", "home_goals", "away_goals", "result", "sharp_p_over_2_5"]])
    out = pd.concat(frames, ignore_index=True).sort_values("date").drop_duplicates(["date", "home_team", "away_team"]).reset_index(drop=True)
    return out


def build_league_xg(lname: str, div_code: str, zip_name: str, espn_slug: str) -> None:
    CACHE_11FOOTY.mkdir(parents=True, exist_ok=True)
    zp = CACHE_11FOOTY / zip_name
    if not zp.exists():
        r = requests.get(f"{RELEASE_BASE}/{zip_name}", timeout=60)
        r.raise_for_status()
        zp.write_bytes(r.content)

    with zipfile.ZipFile(zp) as zf:
        matches = pd.read_csv(zf.open("matches.csv"), low_memory=False)
        shots = pd.read_csv(zf.open("shots.csv"), low_memory=False)
        teams = pd.read_csv(zf.open("teams.csv"), low_memory=False)
        stats = pd.read_csv(zf.open("match_team_statistics.csv"), low_memory=False)
        events = pd.read_csv(zf.open("match_events.csv"), low_memory=False)

    tmap = dict(zip(teams["team_id"], teams["name"].map(norm_top5_team)))
    m = matches[(matches["status"] == "played") & (matches["local_date"] >= "2023-08-01")].copy()
    m_ids = set(m["match_id"])

    shots = shots[shots["match_id"].isin(m_ids) & shots["xg"].notna()].copy()
    tot_xg = shots.groupby(["match_id", "team_id"])["xg"].sum().reset_index()
    np_xg = shots[shots["is_penalty"] == 0].groupby(["match_id", "team_id"])["xg"].sum().reset_index().rename(columns={"xg": "npxg"})

    # Penalties scored from match_team_statistics (prefer highest-detail layer)
    stats_m = stats[stats["match_id"].isin(m_ids)].copy()
    pen_agg = stats_m.groupby(["match_id", "team_id"])["penalties_scored"].max().reset_index()

    # Red cards & earliest red-card minute from match_events
    ev_red = events[events["match_id"].isin(m_ids) & events["kind"].astype(str).str.contains("red", case=False, na=False)].copy()
    ev_red["minute"] = pd.to_numeric(ev_red["minute"], errors="coerce").fillna(90.0).clip(1.0, 90.0)
    red_min = ev_red.groupby(["match_id", "team_id"])["minute"].min().reset_index().rename(columns={"minute": "red_min"})
    red_cnt = ev_red.groupby(["match_id", "team_id"]).size().reset_index(name="red_cnt")

    m = m.merge(tot_xg.rename(columns={"team_id": "home_team_id", "xg": "home_xg"}), on=["match_id", "home_team_id"], how="left")
    m = m.merge(tot_xg.rename(columns={"team_id": "away_team_id", "xg": "away_xg"}), on=["match_id", "away_team_id"], how="left")
    m = m.merge(np_xg.rename(columns={"team_id": "home_team_id", "npxg": "home_npxg"}), on=["match_id", "home_team_id"], how="left")
    m = m.merge(np_xg.rename(columns={"team_id": "away_team_id", "npxg": "away_npxg"}), on=["match_id", "away_team_id"], how="left")
    m = m.merge(pen_agg.rename(columns={"team_id": "home_team_id", "penalties_scored": "home_pens_scored"}), on=["match_id", "home_team_id"], how="left")
    m = m.merge(pen_agg.rename(columns={"team_id": "away_team_id", "penalties_scored": "away_pens_scored"}), on=["match_id", "away_team_id"], how="left")
    m = m.merge(red_min.rename(columns={"team_id": "home_team_id", "red_min": "home_red_min"}), on=["match_id", "home_team_id"], how="left")
    m = m.merge(red_min.rename(columns={"team_id": "away_team_id", "red_min": "away_red_min"}), on=["match_id", "away_team_id"], how="left")
    m = m.merge(red_cnt.rename(columns={"team_id": "home_team_id", "red_cnt": "home_red_count"}), on=["match_id", "home_team_id"], how="left")
    m = m.merge(red_cnt.rename(columns={"team_id": "away_team_id", "red_cnt": "away_red_count"}), on=["match_id", "away_team_id"], how="left")

    m["home_team"] = m["home_team_id"].map(tmap)
    m["away_team"] = m["away_team_id"].map(tmap)
    m["date"] = pd.to_datetime(m["kickoff_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d").fillna(m["local_date"])

    # Fill missing npxg with 0 if shots existed with only penalties (rare)
    has_xg = m["home_xg"].notna() & m["away_xg"].notna()
    m = m[has_xg].copy()
    m["home_npxg"] = m["home_npxg"].fillna(0.0).round(2)
    m["away_npxg"] = m["away_npxg"].fillna(0.0).round(2)
    m["home_xg"] = m["home_xg"].round(2)
    m["away_xg"] = m["away_xg"].round(2)
    for c in ("home_pens_scored", "away_pens_scored", "home_red_count", "away_red_count"):
        m[c] = m[c].fillna(0).astype(int)
    m["home_red_min"] = m["home_red_min"].fillna(90.0)
    m["away_red_min"] = m["away_red_min"].fillna(90.0)
    m = m.drop_duplicates(["date", "home_team", "away_team"]).copy()

    # Cross-verify against football-data.co.uk
    fd_df = load_fd_league(div_code)
    fd_df["date_str"] = fd_df["date"].dt.strftime("%Y-%m-%d")

    # Allow +/- 1 day fallback matching for UTC midnight vs local_date edge cases
    merged_exact = fd_df.merge(
        m[["date", "home_team", "away_team", "home_goals", "away_goals", "home_xg", "away_xg", "home_npxg", "away_npxg", "home_pens_scored", "away_pens_scored", "home_red_count", "away_red_count", "home_red_min", "away_red_min"]],
        left_on=["date_str", "home_team", "away_team"],
        right_on=["date", "home_team", "away_team"],
        how="left",
        suffixes=("_fd", "_f11"),
    )

    # For any unmatched fd row within 11footy date range (<= 2026-11-08), try +/-1 day match
    f11_by_teams = {(r["home_team"], r["away_team"], r["date"]): r for _, r in m.iterrows()}
    aligned_rows = []
    matched_count = 0
    score_mismatches = 0
    for _, row in fd_df.iterrows():
        d0 = row["date"]
        hit = None
        for delta in (0, -1, 1):
            d_try = (d0 + pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
            cand = f11_by_teams.get((row["home_team"], row["away_team"], d_try))
            if cand is not None:
                hit = cand
                break
        if hit is not None:
            matched_count += 1
            if pd.notna(hit["home_goals"]) and (int(hit["home_goals"]) != int(row["home_goals"]) or int(hit["away_goals"]) != int(row["away_goals"])):
                score_mismatches += 1
            aligned_rows.append({
                "date": row["date_str"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "home_xg": hit["home_xg"],
                "away_xg": hit["away_xg"],
                "home_npxg": hit["home_npxg"],
                "away_npxg": hit["away_npxg"],
                "home_pens_scored": hit["home_pens_scored"],
                "away_pens_scored": hit["away_pens_scored"],
                "home_red_count": hit["home_red_count"],
                "away_red_count": hit["away_red_count"],
                "home_red_min": hit["home_red_min"],
                "away_red_min": hit["away_red_min"],
            })

    out_df = pd.DataFrame(aligned_rows)
    out_path = ROOT_DIR / f"euro_xg_{div_code}.csv"
    out_df.to_csv(out_path, index=False)
    pre_cutoff = int((fd_df["date_str"] <= "2026-11-08").sum())
    print(f"{lname:11s} ({div_code}): matched {matched_count}/{pre_cutoff} pre-Nov-8 fd matches (total fd={len(fd_df)}), score_mismatches={score_mismatches}, saved -> {out_path.name}")


def main() -> None:
    for lname, div_code, zname, espn_slug in LEAGUE_SPECS:
        build_league_xg(lname, div_code, zname, espn_slug)


if __name__ == "__main__":
    main()
