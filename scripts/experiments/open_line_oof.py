"""Walk-forward 2020-2024 predictions for the opening-line comparison (descriptive, research only, 2026-12-24).

One model per process; writes ``data/processed/open_oof_<model>.parquet``. Weekly rolling origin, T = kickoff - 24h unless
``--wednesday`` (T = the Wednesday 12:00 ET before the game: last week's results are in, the week's injury reports mostly
are not). Weather models predict test games from the archived day-ahead forecasts. ``tabpfn_v2`` is fit once per season on
the eight seasons before it. ``lgbm`` reads the tweak study's feature table. 2025 (holdout) and 2026 are never read.

    python scripts/experiments/open_line_oof.py ridge_v3
    python scripts/experiments/open_line_oof.py ridge_v2 --wednesday
    python scripts/experiments/open_line_oof.py tabpfn_v2
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from segment_oof import archived_forecasts
from totals_models_compare import MODELS as VARIANTS
from totals_models_compare import build as build_variant

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.bayesian import BayesianStrengthModel, KalmanMarginModel
from nfl_market.models.constant import ConstantModel
from nfl_market.models.elo import EloModel
from nfl_market.models.folds import labelled, prediction_frame, train_end
from nfl_market.models.ridge_model import (
    TARGETS,
    RidgeModel,
    _targets,
    ridge_v2,
    ridge_v3,
)
from nfl_market.models.runner import run_walkforward
from nfl_market.models.xgb_model import WeatherXGB, XGBModel, xgb_v2

SEASONS = list(range(2020, 2025))
BASE = {"constant_v1": ConstantModel, "elo_v1": EloModel, "kalman_gs_v1": KalmanMarginModel,
        "bayes_od_v1": BayesianStrengthModel, "ridge_v1": RidgeModel, "xgb_v1": XGBModel,
        "ridge_v2": ridge_v2, "xgb_v2": xgb_v2}


def wednesday_noon(kickoff_utc: pd.Series) -> pd.Series:
    """The last Wednesday 12:00 ET strictly before each game's Eastern date."""
    day = kickoff_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    back = (day.dt.weekday - 2) % 7
    back = back.where(back > 0, 7)
    t = day - pd.to_timedelta(back, unit="D") + pd.Timedelta(hours=12)
    return t.dt.tz_localize("America/New_York").dt.tz_convert("UTC")


def build(name: str, games: pd.DataFrame):
    if name in BASE:
        return BASE[name]()
    if name not in VARIANTS and name != "ridge_v3" and name != "xgb_v3_huber_35":
        raise SystemExit(f"unknown model {name}")
    fc = archived_forecasts(games)
    if name == "ridge_v3":
        return ridge_v3(fc)
    if name == "xgb_v3_huber_35":
        import xgboost

        assert xgboost.__version__.startswith("3.5"), xgboost.__version__
        return WeatherXGB(name, {"objective": "reg:pseudohubererror", "huber_slope": 10.0}, forecasts=fc)
    m = build_variant(name)
    m.forecasts = fc
    return m


def tabpfn_once_a_season(games: pd.DataFrame) -> pd.DataFrame:
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    rows = hist[hist.season > hist.season.min()].reset_index(drop=True)
    plain = ridge_v3()
    feats = list(plain.features)
    train_x = plain._all_features(hist, rows)[feats]
    test_x = ridge_v3(archived_forecasts(games))._all_features(hist, rows)[feats]
    y = _targets(rows)
    out = []
    for season in SEASONS:
        tr = ((rows.season < season) & (rows.season >= season - 8)).to_numpy()
        te = (rows.season == season).to_numpy()
        preds = {}
        for t in TARGETS:
            reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=20261202,
                                                             n_estimators=4)
            reg.fit(train_x[tr].to_numpy(float), y[t][tr])
            preds[t] = reg.predict(test_x[te].to_numpy(float), output_type="mean")
        out.append(prediction_frame(rows[te], "tabpfn_v2", train_end(rows[tr]),
                                    pred_margin=preds["margin"], pred_total=preds["total"]))
        print(f"tabpfn_v2 {season} done", flush=True)
    return pd.concat(out, ignore_index=True)


def lgbm() -> pd.DataFrame:
    """LightGBM of the 2026-12-22 tweak study, on its cached feature table (tweaks/build_features.py + oa_epa + mkt_rating)."""
    sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "tweaks"))
    import tw
    from lightgbm import LGBMRegressor

    d = pd.read_parquet(ROOT / "data" / "processed" / "tweak_table_oa.parquet")
    feats = tw.XGB_FEATS + [c for c in d if c.startswith(("oa_", "mkt_"))]
    make = lambda _: LGBMRegressor(n_estimators=100, learning_rate=0.03, num_leaves=4, min_child_samples=100, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1,
                                   verbose=-1)
    out = d[["game_id", "season"]].assign(model_id="lgbm", **{f"pred_{t}": tw.walk(d, make, feats, t, SEASONS)
                                                             for t in ("margin", "total")})
    return out[out.season.isin(SEASONS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--wednesday", action="store_true")
    a = ap.parse_args()
    games = load_games()
    games = games[games.season <= max(SEASONS)].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    name = a.model
    if a.model == "lgbm":
        preds = lgbm()
    elif a.model == "tabpfn_v2":
        preds = tabpfn_once_a_season(games)
    else:
        if a.wednesday:
            games["prediction_time_utc"] = wednesday_noon(games["kickoff_utc"])
        model = build(a.model, games)
        preds = run_walkforward(games, [model], SEASONS)
        if a.wednesday:
            name = f"{a.model}@wed"
            preds["model_id"] = name
    preds.attrs = {}
    out = ROOT / "data" / "processed" / f"open_oof_{name}.parquet"
    preds.to_parquet(out, index=False)
    print("wrote", out, len(preds))


if __name__ == "__main__":
    main()
