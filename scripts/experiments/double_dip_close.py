"""Double Dip (25% Ridge / 50% XGBoost / 25% XGBoost-huber) members at closing-line timing, with and without weather.

History: T = kickoff - 24h, walk-forward 2015-2024 without weather; 2019-2024 with the day-ahead forecast archived
at the time (train on recorded weather, predict with forecast; same as the live model). 2026: the no-weather
members are predicted at the same time each saved weather prediction was made.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import season_folds, week_origins
from nfl_market.models.ridge_model import ridge_v2, ridge_v3
from nfl_market.models.runner import _blank_outcomes
from nfl_market.models.xgb_model import WeatherXGB, xgb_v2, xgb_v3
from open_capable_2026_preds import xgb_nowx

HUBER = dict(objective="reg:pseudohubererror", huber_slope=10.0)
OUT = ROOT / "data" / "processed"


def forecasts(g: pd.DataFrame) -> pd.DataFrame:
    """game_forecasts-shaped rows from the archived day-ahead forecasts, whole-game (4 h) window."""
    raw = pd.read_csv(ROOT / "data" / "raw" / "nflverse_games.csv", usecols=["game_id", "stadium_id"])
    m = g[["game_id", "roof", "kickoff_utc"]].merge(raw, on="game_id", how="left")
    cache, rows = {}, []
    for r in m.itertuples(index=False):
        outdoor = str(r.roof).lower() == "outdoors"
        rec = dict(game_id=r.game_id, outdoor=outdoor, fc_wind_mph=np.nan, fc_temp_f=np.nan, fc_precip_mm=np.nan)
        f = ROOT / "data" / "raw" / "forecasts" / f"{r.stadium_id}.json.gz"
        if outdoor and f.exists():
            if r.stadium_id not in cache:
                h = pd.DataFrame(json.load(gzip.open(f, "rt"))["hourly"])
                h["time"] = pd.to_datetime(h["time"], utc=True)
                cache[r.stadium_id] = h.set_index("time").sort_index()
            k = r.kickoff_utc.floor("h")
            w = cache[r.stadium_id].loc[k:k + pd.Timedelta(hours=3)]
            if len(w) == 4 and not w.isna().any().any():
                rec.update(fc_wind_mph=w["wind_speed_10m_previous_day1"].mean(),
                           fc_temp_f=w["temperature_2m_previous_day1"].mean(),
                           fc_precip_mm=w["precipitation_previous_day1"].sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def run(g, folds, models, path):
    by_id, out = g.set_index("game_id", drop=False), []
    for fold in folds:
        for o in week_origins(g, fold):
            train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
            test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
            assert train["label_available_at_utc"].max() <= test["prediction_time_utc"].min()
            for m in models:
                p = m.fit(train).predict(test)
                out.append(p[["game_id", "pred_margin", "pred_total"]].assign(model_id=m.model_id))
        print(f"fold {fold.fold_id} done", flush=True)
        pd.concat(out, ignore_index=True).to_parquet(path, index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_games()
    g = g[(g.season < 2026) | g.home_score.notna()].reset_index(drop=True)
    assert not is_holdout(g["game_id"]).any()
    g["prediction_time_utc"] = g["kickoff_utc"] - pd.Timedelta(hours=24)

    nowx = [ridge_v2(), xgb_v2(), xgb_nowx("huber_nowx", HUBER)]
    saved = pd.read_csv(ROOT / "docs/results/experiments/open_grade_2026_preds.csv")
    made = pd.to_datetime(saved[saved.model_id == "ridge_v3"].set_index("game_id")["made_utc"], utc=True)
    g26 = g.copy()
    g26.loc[g26.game_id.isin(made.index), "prediction_time_utc"] = g26.game_id.map(made)
    g26 = g26[(g26.season < 2026) | g26.game_id.isin(made.index)].reset_index(drop=True)
    run(g26, season_folds(g26, [2026]), nowx, OUT / "dd_nowx_2026.parquet")

    h = g[g.season <= 2024].reset_index(drop=True)
    fc = forecasts(h[h.season >= 2019])
    print("outdoor 2019-24 games without a forecast:", int((fc.outdoor & fc.fc_wind_mph.isna()).sum()),
          "of", int(fc.outdoor.sum()), flush=True)
    wx = [ridge_v3(fc), xgb_v3(fc), WeatherXGB("huber_wx", HUBER, forecasts=fc)]
    run(h, season_folds(h, list(range(2019, 2025))), wx, OUT / "dd_wx_2019_2024.parquet")
    run(h, season_folds(h, list(range(2015, 2025))), nowx, OUT / "dd_nowx_2015_2024.parquet")


if __name__ == "__main__":
    main()
