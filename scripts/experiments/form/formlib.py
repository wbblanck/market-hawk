"""Shared helpers for the recent-form study (research only; see docs/methodology/preregistration_recent_form.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import franchise, load_games  # noqa: E402

PANEL = ROOT / "data" / "raw" / "form" / "side_game.parquet"
OUTDIR = ROOT / "docs" / "results" / "experiments"
DEV_SEASONS = list(range(2012, 2018))      # tuning seasons (2011 = warm-up history)
TEST_SEASONS = list(range(2018, 2025))     # primary scored seasons
ALL_SEASONS = list(range(2011, 2025))


def load_panel(seasons=None) -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    if seasons is not None:
        p = p[p["season"].isin(seasons)]
    return p.reset_index(drop=True)


def game_table() -> pd.DataFrame:
    """Schedule/results (holdout excluded) with franchise keys; one row per game."""
    g = load_games()
    g = g.assign(home=g["home_franchise"].astype(str), away=g["away_franchise"].astype(str))
    return g


def side_games(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (game, offense team) with the opponent's offence (= this team's defence) alongside.

    Adds ``def_*`` columns (the opponent's offensive stats in the same game) and ``margin`` for the team, kickoff,
    label time and home flag. Rows without a final score (live 2026 games) keep NaN margin.
    """
    p = load_panel() if panel is None else panel
    g = game_table()
    p = p[p["game_id"].isin(g["game_id"])]
    stat_cols = [c for c in p.columns if c not in ("game_id", "team", "opp", "season", "week", "season_type")]
    o = p[["game_id", "team"] + stat_cols].rename(columns={"team": "opp", **{c: f"def_{c}" for c in stat_cols}})
    sg = p.merge(o, on=["game_id", "opp"], how="inner")
    gi = g.set_index("game_id")
    sg["home"] = (sg["team"].to_numpy() == gi.loc[sg["game_id"], "home"].to_numpy())
    sg["kickoff_utc"] = gi.loc[sg["game_id"], "kickoff_utc"].to_numpy()
    sg["label_utc"] = gi.loc[sg["game_id"], "label_available_at_utc"].to_numpy()
    hs, as_ = gi.loc[sg["game_id"], "home_score"].to_numpy(), gi.loc[sg["game_id"], "away_score"].to_numpy()
    sg["pts_for"] = np.where(sg["home"], hs, as_)
    sg["pts_against"] = np.where(sg["home"], as_, hs)
    sg["margin"] = sg["pts_for"] - sg["pts_against"]
    sg["neutral"] = gi.loc[sg["game_id"], "neutral_site"].to_numpy()
    sg["game_type"] = gi.loc[sg["game_id"], "game_type"].to_numpy()
    sg["week"] = gi.loc[sg["game_id"], "week"].to_numpy()
    return sg.sort_values(["season", "kickoff_utc", "game_id", "team"]).reset_index(drop=True)


def safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)
