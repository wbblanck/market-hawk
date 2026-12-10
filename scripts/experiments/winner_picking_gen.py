"""Rebuild the 2021-2024 walk-forward predictions of every tracked model (data/processed is gitignored, so a fresh session has none).

Same recipes as the earlier tables: step-3 walk-forward models (run_walkforward.py list), the five totals-compare variants
(totals_models_compare.py, recorded weather), TabPFN once-a-season (hf_ci branch file) and TabPFN weekly (committed parquet).
2025 is never read; 2026 predictions are in /mnt/project-files/market-hawk/predictions_2026/.

    python scripts/experiments/winner_picking_gen.py step3     # -> data/processed/wp_step3.parquet
    python scripts/experiments/winner_picking_gen.py variants  # -> data/processed/wp_variants.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import pandas as pd

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.bayesian import BayesianStrengthModel, KalmanMarginModel
from nfl_market.models.constant import ConstantModel
from nfl_market.models.elo import EloModel
from nfl_market.models.ridge_model import RidgeModel, ridge_v2, ridge_v3
from nfl_market.models.runner import run_walkforward
from nfl_market.models.xgb_model import XGBModel, xgb_v2

SEASONS = [2021, 2022, 2023, 2024]


def main(which: str) -> None:
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    if which == "step3":
        models = [ConstantModel(), EloModel(), KalmanMarginModel(), BayesianStrengthModel(), RidgeModel(), XGBModel(), ridge_v2(), xgb_v2(), ridge_v3()]
    else:
        import totals_models_compare as tc
        models = [tc.build(n) for n in tc.MODELS]
    preds = run_walkforward(games, models, SEASONS, verbose=True)
    preds.attrs = {}
    out = ROOT / "data" / "processed" / f"wp_{which}.parquet"
    preds.to_parquet(out, index=False)
    print("wrote", out, len(preds), preds.model_id.value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
