"""Historical opening and closing lines from AusSportsBetting's NFL file, joined to nflverse games (research only).

Source: https://www.aussportsbetting.com/historical_data/nfl.xlsx (free, **personal use only**: never commit the
file or any row-level extract of it to this public repo; ``data/raw`` is gitignored). Book behind the numbers:
Pinnacle 2014 - Feb 2018, bet365 Sep 2018 - Feb 2025 (per the file's notes). "Open" is the first price the site
recorded, "Close" the last before kickoff. Lines are home-team handicaps (home -3.5 = home favoured by 3.5).

The cloud proxy blocks the site, so the file is fetched with a Firecrawl scrape (markdown table, 1 credit) and
parsed here; a downloaded .xlsx works too. Rows dated 2025-08-01 or later (the 2025 holdout season and the live
2026 season) are dropped at parse time and never reach the output.

    python scripts/experiments/asb_lines.py --src <firecrawl markdown or nfl.xlsx>   # -> data/raw/asb_lines.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.holdout import holdout_seasons

OUT = ROOT / "data" / "raw" / "asb_lines.parquet"
CUTOFF = pd.Timestamp("2025-08-01")  # first day of the 2025 holdout season; nothing on/after is kept

TEAM = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Oakland Raiders": "OAK", "Los Angeles Chargers": "LAC", "San Diego Chargers": "SD",
    "Los Angeles Rams": "LA", "St. Louis Rams": "STL", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
    "Washington Football Team": "WAS", "Washington Redskins": "WAS",
}
KEEP = {"Date": "date", "Home Team": "home", "Away Team": "away",
        "Home Line Open": "home_line_open", "Home Line Close": "home_line_close",
        "Home Line Odds Open": "home_line_odds_open", "Away Line Odds Open": "away_line_odds_open",
        "Home Line Odds Close": "home_line_odds_close", "Away Line Odds Close": "away_line_odds_close",
        "Total Score Open": "total_open", "Total Score Close": "total_close",
        "Total Score Over Open": "over_odds_open", "Total Score Under Open": "under_odds_open",
        "Total Score Over Close": "over_odds_close", "Total Score Under Close": "under_odds_close",
        "Home Odds Open": "home_ml_open", "Away Odds Open": "away_ml_open"}


def _from_markdown(path: Path) -> pd.DataFrame:
    lines = path.read_text().split("\n")
    hdr = next(l for l in lines if l.startswith("| Date"))
    cols = [c.strip() for c in hdr.strip().strip("|").split("|")]
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if l[:4] in ("| 19", "| 20")]
    return pd.DataFrame([r for r in rows if len(r) == len(cols)], columns=cols)


def parse(src: Path) -> pd.DataFrame:
    raw = pd.read_excel(src, header=1) if src.suffix.lower() in (".xlsx", ".xls") else _from_markdown(src)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw[raw["Date"] < CUTOFF]  # holdout + live season dropped before anything else is read
    df = raw[list(KEEP)].rename(columns=KEEP)
    for c in KEEP.values():
        if c not in ("date", "home", "away"):
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    df["home_abbr"], df["away_abbr"] = df["home"].map(TEAM), df["away"].map(TEAM)
    if df["home_abbr"].isna().any() or df["away_abbr"].isna().any():
        raise ValueError("unmapped team names: " + str(set(df.loc[df.home_abbr.isna(), "home"])))
    return df.drop(columns=["home", "away"]).reset_index(drop=True)


def join_games(lines: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """game_id for each line row: same home and away franchise, gameday within one day. Unmatched rows dropped."""
    g = games[["game_id", "season", "kickoff_utc", "home_team", "away_team"]].copy()
    g["gameday"] = g["kickoff_utc"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    g = g.drop(columns="kickoff_utc")
    m = lines.merge(g, left_on=["home_abbr", "away_abbr"], right_on=["home_team", "away_team"], how="inner")
    m = m[(m["gameday"] - m["date"]).abs() <= pd.Timedelta(days=1)]
    m = m.drop_duplicates("game_id")
    if m["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in ASB lines")
    return m.drop(columns=["home_team", "away_team", "home_abbr", "away_abbr"]).reset_index(drop=True)


def load(path: Path = OUT) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/experiments/asb_lines.py --src <file>")
    df = pd.read_parquet(path)
    if df["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in ASB lines")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    a = ap.parse_args()
    from nfl_market.data.games import load_games

    games = load_games()
    lines = join_games(parse(a.src), games[games.season <= 2024])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(lines)} games, seasons {lines.season.min()}-{lines.season.max()}")
    print(lines.groupby("season").size().to_string())


if __name__ == "__main__":
    main()
