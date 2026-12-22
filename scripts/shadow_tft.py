"""tft_v1 for the weekly shadow ledger: the small Temporal Fusion Transformer of ``experiments/tweaks/tft.py`` on upcoming games.

Shadow-tracked at Will's request (2026-12-22), paper only. Same recipe as its backtest (docs/results/experiments/lgbm_tft_combine.md):
16 hidden units, dropout 0.3, each team's last 16 games, five seeds averaged, trained once per season on the seasons before it (2025 is
never loaded). The training data and seeds do not change during a season, so each run rebuilds the same networks and only the
upcoming games' inputs move.

Two of its input groups are not in the picks model: opponent-adjusted EPA ratings, and ratings from the closing lines of games already
played. The upcoming game's own line is never an input (it is blanked here).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments" / "tweaks")]

import numpy as np
import pandas as pd

HIDDEN, DROPOUT, SEEDS = 16, 0.3, 5
META = ["game_id", "season", "game_type", "kickoff_utc", "home_team", "away_team", "home_score", "away_score", "label_available_at_utc"]


def live_table(games: pd.DataFrame, as_of: pd.Timestamp, upcoming: pd.DataFrame) -> pd.DataFrame:
    """One feature row per game: every game labelled before ``as_of``, then the upcoming ones with scores and lines blank."""
    import mkt_rating
    import oa_epa
    from nfl_market.data.games import load_nflverse_lines
    from nfl_market.data.nflverse_ext import EXT_DIR, TEAM_PANEL
    from nfl_market.models.folds import labelled, prediction_time
    from nfl_market.models.ridge_model import WeatherRidge

    hist = games[labelled(games) & (games["label_available_at_utc"] < as_of)].sort_values(["kickoff_utc", "game_id"])
    new = upcoming.sort_values(["kickoff_utc", "game_id"]).copy()
    new["home_score"] = new["away_score"] = float("nan")
    new["label_available_at_utc"] = pd.Series(pd.NaT, index=new.index, dtype=hist["label_available_at_utc"].dtype)
    rows = pd.concat([hist[hist["season"] > hist["season"].min()], new], ignore_index=True)
    f = WeatherRidge("ridge_v3")._all_features(hist, rows)
    f.insert(0, "game_id", rows["game_id"].to_numpy())
    d = rows[META].merge(f, on="game_id")
    d["T"] = prediction_time(rows).to_numpy()
    d["T"] = pd.to_datetime(d["T"], utc=True).astype(d["label_available_at_utc"].dtype)
    d = d.merge(load_nflverse_lines()[["game_id", "spread_line", "total_line"]], on="game_id", how="left")
    is_new = d["game_id"].isin(set(new["game_id"]))
    d.loc[is_new, ["spread_line", "total_line"]] = np.nan
    d["margin"], d["total"] = d["home_score"] - d["away_score"], d["home_score"] + d["away_score"]
    d = d.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    recent = d[d["season"] >= 2004]
    d = d.merge(oa_epa.build(recent, pd.read_parquet(EXT_DIR / TEAM_PANEL), 16.0, 300.0), on="game_id", how="left")
    d = d.merge(mkt_rating.build(recent, 16.0, 20.0), on="game_id", how="left")
    # an unplayed game must never count as history for another one: give it a label time far in the future
    late = d["label_available_at_utc"].isna()
    d.loc[late, "label_available_at_utc"] = d.loc[late, "kickoff_utc"] + pd.Timedelta(days=3650)
    return d


def predict(games: pd.DataFrame, as_of: pd.Timestamp, upcoming: pd.DataFrame, forecasts: pd.DataFrame | None,
            seeds: int = SEEDS) -> dict[str, tuple[float, float]]:
    """game_id -> (margin, total) for the upcoming games."""
    import tft
    from nfl_market.features.weather import WEATHER_COLUMNS, WeatherFeatures

    d = live_table(games, as_of, upcoming)
    ids = set(upcoming["game_id"])
    now = d[d["season"].isin(set(upcoming["season"]))]
    wx = WeatherFeatures(forecasts=forecasts).features(now)
    wx.index = now["game_id"].to_numpy()
    arrays = tft.data(d, wx[list(WEATHER_COLUMNS)])
    out: dict[str, tuple[float, float]] = {}
    for season in sorted(set(upcoming["season"].astype(int))):
        runs = [(te, p) for _, _, te, p in tft.pool([(season, HIDDEN, DROPOUT, k) for k in range(seeds)], arrays)]
        mean = np.mean([p for _, p in runs], axis=0)
        for gid, (m, t) in zip(d["game_id"].iloc[runs[0][0]], mean):
            if gid in ids:
                out[gid] = (float(m), float(t))
    return out
