"""Double Dip members for seasons before the expert panel's data, one season per call (day-before timing).

    python expert_backtest_members.py nowx|rec|fc SEASON...
nowx = no weather; rec = weather recorded at the game (optimistic stand-in); fc = archived day-ahead forecast (2018 on).
"""
import sys

import pandas as pd

import double_dip_close as dd

kind, seasons = sys.argv[1], [int(s) for s in sys.argv[2:]]
g = dd.load_games()
g = g[g.season <= 2024].reset_index(drop=True)
g["prediction_time_utc"] = g["kickoff_utc"] - pd.Timedelta(hours=24)
for s in seasons:
    path = dd.OUT / f"xb_{kind}_{s}.parquet"
    if path.exists():
        continue
    h = g[g.season <= s].reset_index(drop=True)
    if kind == "nowx":
        models = [dd.ridge_v2(), dd.xgb_v2(), dd.xgb_nowx("huber_nowx", dd.HUBER)]
    else:
        fc = dd.forecasts(h[h.season == s]) if kind == "fc" else None
        if fc is not None:
            print("outdoor games without a forecast:", int((fc.outdoor & fc.fc_wind_mph.isna()).sum()), "of", int(fc.outdoor.sum()))
        models = [dd.ridge_v3(fc), dd.xgb_v3(fc), dd.WeatherXGB("huber_wx", dd.HUBER, forecasts=fc)]
    dd.run(h, dd.season_folds(h, [s]), models, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
