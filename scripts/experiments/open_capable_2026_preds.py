"""2026 predictions from every model that can run when the line opens: T = kickoff - 6 days (research only, 2026-12-31).

Models that need weather are run without it (no six-day forecast was ever validated), so ``ridge_v3`` is ``ridge_v2`` here
and the XGBoost variants run on the ``xgb_v2`` features. Combos keep their by_year_table names with the weatherless members.
The 2026 injury rows carry no ``date_modified``, which ``features.external`` treats as "already available"; here they are
dated in the far future, so no model sees a 2026 injury report six days out (historical rows keep their own timestamps).
2025 is never read. Models refit weekly, as in the walk-forward runner.

``--tuesday`` moves T to 12:00 ET on the Tuesday of game week and counts results 8 hours after kickoff instead of the
next Wednesday noon, so last week's games are in (what a bettor has on Tuesday; weather is still left out).

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/open_capable_2026_preds.py --out <csv>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

from by_year_table import BL, COMBOS, COMBOS_W
from nfl_market.data.games import load_games
from nfl_market.features import external
from nfl_market.holdout import is_holdout
from nfl_market.models.bayesian import BayesianStrengthModel, KalmanMarginModel
from nfl_market.models.constant import ConstantModel
from nfl_market.models.elo import EloModel
from nfl_market.models.folds import season_folds, week_origins
from nfl_market.models.ridge_model import RidgeModel, ridge_v2
from nfl_market.models.runner import _blank_outcomes
from nfl_market.models.tabpfn_model import TabPFNModel
from nfl_market.models.xgb_model import XGBModel, xgb_v2
from open_timing_2026 import tuesday_noon

LEAD = pd.Timedelta(days=6)


def hide_untimed_injuries() -> None:
    panels = dict(external.default_panels())
    inj = panels["injuries"].copy()
    dm = pd.to_datetime(inj["date_modified"], utc=True, errors="coerce")
    bad = dm.isna() & inj["season"].astype(int).ge(2026)
    inj["date_modified"] = dm.mask(bad, pd.Timestamp("2100-01-01", tz="UTC"))
    print(f"injury rows with no timestamp hidden: {int(bad.sum())}")
    panels["injuries"] = inj
    external.set_panels(panels)


def xgb_nowx(name: str, params: dict) -> XGBModel:
    """Weatherless XGBoost variant: xgb_v2 features with the variant's settings (huber starts at league averages)."""
    m = XGBModel(params, name, extra=external.EXTERNAL_COLUMNS)
    if params.get("objective") == "reg:pseudohubererror":
        def make(target, hp, m=m):
            from xgboost import XGBRegressor

            return XGBRegressor(**dict(m.params, base_score=45.0 if target == "total" else 2.0))
        m._make = make
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tuesday", action="store_true")
    a = ap.parse_args()
    hide_untimed_injuries()
    g = load_games()
    g = g[(g.season < 2026) | g.home_score.notna()].reset_index(drop=True)
    assert not is_holdout(g["game_id"]).any()
    if a.tuesday:
        g["label_available_at_utc"] = (g["kickoff_utc"] + pd.Timedelta(hours=8)).where(g["home_score"].notna())
        g["prediction_time_utc"] = g["kickoff_utc"].map(tuesday_noon)
    else:
        g["prediction_time_utc"] = g["kickoff_utc"] - LEAD
    by_id = g.set_index("game_id", drop=False)
    models = [ConstantModel(), EloModel(), KalmanMarginModel(), BayesianStrengthModel(), RidgeModel(), XGBModel(),
              ridge_v2(), xgb_v2(),
              xgb_nowx("xgb_v3_shallow", dict(max_depth=2, n_estimators=200, learning_rate=0.03)),
              xgb_nowx("xgb_v3_deep", dict(max_depth=4, n_estimators=300, learning_rate=0.02)),
              xgb_nowx("xgb_v3_huber", dict(objective="reg:pseudohubererror", huber_slope=10.0))]
    tab = TabPFNModel("tabpfn_v2_wk")
    tab.features = ridge_v2().features
    out = []
    for o in week_origins(g, season_folds(g, [2026])[0]):
        t0 = time.time()
        train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
        test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
        assert train["label_available_at_utc"].max() < test["prediction_time_utc"].min()
        preds = [(m.model_id, m.fit(train).predict(test)) for m in models]
        tab.fit(train)
        preds.append(("tabpfn_v2_wk", tab.predict(test)))
        preds.append(("tabpfn_v2", tab.predict(test, train_seasons=(2017, 2024))))
        for name, p in preds:
            out.append(p[["game_id", "pred_margin", "pred_total"]].assign(model_id=name))
        print(f"week {o.week}: train {len(train)} test {len(test)} {time.time() - t0:.0f}s", flush=True)
        save(pd.concat(out, ignore_index=True), g, a.out, "Tuesday noon" if a.tuesday else "six days out")


def save(p: pd.DataFrame, games: pd.DataFrame, out: str, src: str = "six days out") -> None:
    base = {m: x.set_index("game_id")[["pred_margin", "pred_total"]] for m, x in p.groupby("model_id")}
    # weatherless member names: ridge_v3 -> ridge_v2, xgb_v3 -> xgb_v2
    same = {"ridge_v3": "ridge_v2", "xgb_v3": "xgb_v2"}
    for name, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        if name == "blend_rx2":      # identical to blend_rx3 without weather
            continue
        parts = [same.get(k, k) for k in parts]
        m = sum(base[k] for k in parts) / len(parts)
        p = pd.concat([p, m.reset_index().assign(model_id=name)], ignore_index=True)
    t = games.set_index("game_id")["prediction_time_utc"]
    p["made_utc"] = p.game_id.map(t).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    p["src"] = src
    p.sort_values(["game_id", "model_id"]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
