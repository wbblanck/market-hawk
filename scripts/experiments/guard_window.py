"""Bad-weather guard: first three hours vs whole game (4 hourly values) of the day-ahead forecast, 2019-2024.

For outdoor games the guard would flag (forecast wind >= 15 mph or rain/snow >= 1 mm over the window), how far
ridge_v2 (the model without weather) over-predicted the total, and how the over did against the nflverse line.
Uses the OOF predictions of ``weather_backtest.py --forecast``. 2025 (holdout) is not read.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import pandas as pd

import weather_backtest as wb
from nfl_market.data.games import load_games

games = load_games(include_weather=True)
games = games[games.season.between(2019, 2024)].reset_index(drop=True)
oof = pd.read_parquet(ROOT / "data" / "processed" / "weather_fc_oof_predictions.parquet")
p = oof[oof.model_id == "ridge_v2"].drop_duplicates("game_id").set_index("game_id")["pred_total"]
lines = wb.load_nflverse_lines().set_index("game_id")["total_line"]
g = games.set_index("game_id")
actual = g.home_score + g.away_score
rows = []
for h in (3, 4):
    wb.set_fc_hours(h)
    f = wb.forecast_features(games)
    flag = (f.wx_outdoor == 1) & ((f.wx_wind >= 15) | (f.wx_precip == 1))
    ids = f.index[flag.fillna(False)].intersection(p.index)
    over = (actual[ids] > lines.reindex(ids)).astype(float).where(actual[ids] != lines.reindex(ids))
    rows.append({"window": f"kickoff hour + {h - 1} h", "flagged games": len(ids),
                 "ridge_v2 total minus actual": round(float((p[ids] - actual[ids]).mean()), 2),
                 "line minus actual": round(float((lines.reindex(ids) - actual[ids]).mean()), 2),
                 "over hit rate vs line": round(float(over.mean()), 3)})
    if h == 3:
        base = set(ids)
    else:
        extra = sorted(set(ids) - base)
        rows.append({"window": "flagged only by the whole-game window", "flagged games": len(extra),
                     "ridge_v2 total minus actual": round(float((p[extra] - actual[extra]).mean()), 2),
                     "line minus actual": round(float((lines.reindex(extra) - actual[extra]).mean()), 2),
                     "over hit rate vs line": round(float((actual[extra] > lines.reindex(extra)).mean()), 3)})
print(wb.md(pd.DataFrame(rows)))
