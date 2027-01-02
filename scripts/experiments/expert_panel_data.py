"""Shared research file for the three-reviewer panel: 2015-2024 regular season, one row per game (2025/2026 never written)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
from double_dip_close import forecasts  # noqa: E402
from nfl_market.data.games import _read_raw, load_games, load_nflverse_lines  # noqa: E402
from nfl_market.features.weather import WEATHER_COLUMNS, default_recorded, forecast_table  # noqa: E402
from nfl_market.models.bayesian import KalmanMarginModel  # noqa: E402
from nfl_market.models.elo import EloModel  # noqa: E402
from nfl_market.models.folds import season_folds, week_origins  # noqa: E402
from nfl_market.models.ridge_model import RidgeModel, ridge_v2  # noqa: E402
from nfl_market.models.runner import _blank_outcomes  # noqa: E402

OUT = Path(sys.argv[1])
g = load_games()
g = g[g.season <= 2024].reset_index(drop=True)
g["prediction_time_utc"] = g["kickoff_utc"] - pd.Timedelta(hours=24)
by_id, out = g.set_index("game_id", drop=False), []
models = [EloModel(), KalmanMarginModel(), RidgeModel()]
for fold in season_folds(g, list(range(2015, 2025))):
    for o in week_origins(g, fold):
        train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
        test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
        for m in models:
            out.append(m.fit(train).predict(test)[["game_id", "pred_margin", "pred_total"]].assign(model_id=m.model_id))
    print(fold.fold_id, flush=True)
base = pd.concat(out)

raw = _read_raw(None)
keep = ["game_id", "season", "week", "game_type", "gameday", "weekday", "gametime", "home_team", "away_team", "home_score",
        "away_score", "location", "home_rest", "away_rest", "div_game", "roof", "surface", "stadium_id", "home_moneyline",
        "away_moneyline", "spread_line", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds",
        "home_qb_name", "away_qb_name", "home_coach", "away_coach"]
t = raw[keep].copy()
t["season"] = t.season.astype(int)
t = t[t.season.between(2015, 2024) & t.game_type.eq("REG")].set_index("game_id")
for c in ["home_score", "away_score", "spread_line", "total_line"]:
    t[c] = pd.to_numeric(t[c])
t["margin"], t["total"] = t.home_score - t.away_score, t.home_score + t.away_score


def add(d, model, name):
    x = d[d.model_id == model].drop_duplicates("game_id").set_index("game_id")
    t[f"{name}__m"], t[f"{name}__t"] = x.pred_margin.reindex(t.index), x.pred_total.reindex(t.index)


P = ROOT / "data" / "processed"
tue, now, wx = (pd.read_parquet(P / f) for f in ["c5_members_2015_2024.parquet", "dd_nowx_2015_2024.parquet", "dd_wx_2019_2024.parquet"])
for m, n in [("ridge_v2", "tue_ridge"), ("xgb_v2", "tue_xgb"), ("xgb_v3_huber", "tue_huber"), ("xgb_v3_shallow", "tue_shallow")]:
    add(tue, m, n)
for m, n in [("ridge_v2", "d1_ridge"), ("xgb_v2", "d1_xgb"), ("huber_nowx", "d1_huber")]:
    add(now, m, n)
for m, n in [("ridge_v3", "wx_ridge"), ("xgb_v3", "wx_xgb"), ("huber_wx", "wx_huber")]:
    add(wx, m, n)
for m, n in [("elo_v1", "d1_elo"), ("kalman_gs_v1", "d1_kalman"), ("ridge_v1", "d1_ridge_basic")]:
    add(base, m, n)
tab = pd.concat([pd.read_parquet(ROOT / f"docs/results/experiments/tabpfn_weekly/tabpfn_weekly_{s}.parquet") for s in range(2021, 2025)])
add(tab, "tabpfn_v2_wk", "d1_tabpfn")
assert t.season.max() <= 2024
t.reset_index().to_parquet(OUT / "games.parquet", index=False)

m = ridge_v2()
hist = g[g.home_score.notna()].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
f = m._all_features(hist, hist)[list(m.features)]
f.index = hist.game_id
rec = default_recorded().reindex(f.index)[list(WEATHER_COLUMNS)].add_prefix("rec_")
fc = forecast_table(forecasts(g[g.season >= 2019])).reindex(f.index)[list(WEATHER_COLUMNS)].add_prefix("fc_")
f = f.join(rec).join(fc)
f.insert(0, "season", hist.season.to_numpy()); f["week"] = hist.week.to_numpy(); f.insert(1, "game_type", hist.game_type.to_numpy())
f["y_margin"], f["y_total"] = (hist.home_score - hist.away_score).to_numpy(), (hist.home_score + hist.away_score).to_numpy()
f["label_available_at_utc"], f["prediction_time_utc"] = hist.label_available_at_utc.to_numpy(), hist.prediction_time_utc.to_numpy()
ln = load_nflverse_lines().set_index("game_id")
f["past_spread_line"], f["past_total_line"] = ln.spread_line.reindex(f.index), ln.total_line.reindex(f.index)
f = f[f.season >= 2006]
assert f.season.max() <= 2024
f.reset_index().to_parquet(OUT / "features.parquet", index=False)
for n in ["team_game_epa", "qb_game"]:
    d = pd.read_parquet(ROOT / f"data/raw/nflverse_ext/{n}.parquet")
    d[d.season.between(2006, 2024)].to_parquet(OUT / f"{n}.parquet", index=False)
print(t.shape, f.shape, t.filter(like="__").notna().sum().to_dict()); print(f.columns.tolist())
