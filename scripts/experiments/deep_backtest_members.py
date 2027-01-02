"""xgb_v3_deep by season, day-before timing. fc = archived day-ahead forecast (2018 on); rec = recorded weather (before 2018)."""
import sys

import pandas as pd

import double_dip_close as dd

g = dd.load_games()
g = g[g.season <= 2024].reset_index(drop=True)
g["prediction_time_utc"] = g["kickoff_utc"] - pd.Timedelta(hours=24)
for s in map(int, sys.argv[1:]):
    path = dd.OUT / f"deep_{s}.parquet"
    if path.exists():
        continue
    h = g[g.season <= s].reset_index(drop=True)
    fc = dd.forecasts(h[h.season == s]) if s >= 2018 else None
    if fc is not None:
        assert not (fc.outdoor & fc.fc_wind_mph.isna()).any()
    m = dd.WeatherXGB("xgb_v3_deep", dict(max_depth=4, n_estimators=300, learning_rate=0.02), forecasts=fc)
    dd.run(h, dd.season_folds(h, [s]), [m], path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
