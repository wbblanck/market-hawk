"""2026 walk-forward predictions for the remaining models: xgb_v3_deep, bayes_od_v1, constant_v1 (same setup as top5_2026_run.py).

    python scripts/experiments/rest_2026_run.py    # -> data/processed/rest_2026.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import totals_models_compare as tc
import weather_backtest as wb
from segment_oof import archived_forecasts

from nfl_market.data.games import load_games
from nfl_market.models.bayesian import BayesianStrengthModel
from nfl_market.models.constant import ConstantModel
from nfl_market.models.runner import run_walkforward


def main() -> None:
    wb.FC_DIR = ROOT / "data" / "raw" / "forecasts_2026"
    games = load_games()
    games = games[(games.season < 2026) | ((games.season == 2026) & games.home_score.notna())].reset_index(drop=True)
    fc = archived_forecasts(games[games.season == 2026])
    deep = tc.build("xgb_v3_deep"); deep.set_forecasts(fc)
    preds = run_walkforward(games, [deep, BayesianStrengthModel(), ConstantModel()], [2026], verbose=True)
    preds.attrs = {}
    out = ROOT / "data" / "processed" / "rest_2026.parquet"
    preds.to_parquet(out, index=False)
    print("wrote", out, len(preds), preds.model_id.unique(), flush=True)


if __name__ == "__main__":
    main()
