"""c5's four members (no weather), Tuesday-noon timing, walk-forward 2015-2024, for trying other weights (research only).

    python scripts/experiments/c5_weights_history.py --out data/processed/c5_members_2015_2024.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from nfl_market.data.games import load_games
from nfl_market.features import external
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import season_folds, week_origins
from nfl_market.models.ridge_model import ridge_v2
from nfl_market.models.runner import _blank_outcomes
from nfl_market.models.xgb_model import xgb_v2
from open_capable_2026_preds import xgb_nowx
from open_timing_2026 import tuesday_noon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = load_games()
    g = g[g.season <= 2024].reset_index(drop=True)
    assert not is_holdout(g["game_id"]).any()
    g["label_available_at_utc"] = (g["kickoff_utc"] + pd.Timedelta(hours=8)).where(g["home_score"].notna())
    g["prediction_time_utc"] = g["kickoff_utc"].map(tuesday_noon)
    by_id = g.set_index("game_id", drop=False)
    models = [ridge_v2(), xgb_v2(),
              xgb_nowx("xgb_v3_huber", dict(objective="reg:pseudohubererror", huber_slope=10.0)),
              xgb_nowx("xgb_v3_shallow", dict(max_depth=2, n_estimators=200, learning_rate=0.03))]
    out = []
    for fold in season_folds(g, list(range(2015, 2025))):
        for o in week_origins(g, fold):
            train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
            test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
            assert train["label_available_at_utc"].max() < test["prediction_time_utc"].min()
            for m in models:
                p = m.fit(train).predict(test)
                out.append(p[["game_id", "pred_margin", "pred_total"]].assign(model_id=m.model_id))
        print(f"fold {fold.fold_id} done", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(out, ignore_index=True).to_parquet(a.out, index=False)


if __name__ == "__main__":
    main()
