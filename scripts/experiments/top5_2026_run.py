"""Walk-forward 2026 (weeks 1-13) predictions for the models in the top-5 comparison (research only).

Same setup as blend_2026_backfill.py: train on 1999-2024 plus completed 2026 games, weekly refits, forecast weather for
weather models. Adds ridge_v2, xgb_v2, ridge_v1, xgb_v1, elo_v1, kalman_gs_v1, xgb_v3_huber, xgb_v3_shallow, ridge_v3_int.
ridge_v3 and xgb_v3 are reused from data/processed/blend_2026_backfill.parquet.

    python scripts/experiments/top5_2026_run.py    # -> data/processed/top5_2026.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import totals_models_compare as tc
import weather_backtest as wb
from segment_oof import archived_forecasts

from nfl_market.data.games import load_games
from nfl_market.models.bayesian import KalmanMarginModel
from nfl_market.models.elo import EloModel
from nfl_market.models.ridge_model import RidgeModel, ridge_v2
from nfl_market.models.runner import run_walkforward
from nfl_market.models.xgb_model import XGBModel, xgb_v2

OUT = ROOT / "data" / "processed" / "top5_2026.parquet"


def main() -> None:
    wb.FC_DIR = ROOT / "data" / "raw" / "forecasts_2026"
    games = load_games()
    games = games[(games.season < 2026) | ((games.season == 2026) & games.home_score.notna())].reset_index(drop=True)
    fc = archived_forecasts(games[games.season == 2026])
    models = [ridge_v2(), xgb_v2(), RidgeModel(), XGBModel(), EloModel(), KalmanMarginModel(),
              tc.build("xgb_v3_huber").set_forecasts(fc) if hasattr(tc.build("xgb_v3_huber"), "set_forecasts") else tc.build("xgb_v3_huber"),
              tc.build("xgb_v3_shallow"), tc.build("ridge_v3_int")]
    for m in models:
        if hasattr(m, "set_forecasts"):
            m.set_forecasts(fc)
    preds = run_walkforward(games, models, [2026], verbose=True)
    preds.attrs = {}
    preds.to_parquet(OUT, index=False)
    print("wrote", OUT, len(preds), preds.model_id.unique(), flush=True)


if __name__ == "__main__":
    main()
