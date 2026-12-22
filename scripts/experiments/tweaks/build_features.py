"""Build one point-in-time feature table for every game 2000-2024 (+2026 played games) once, so tweak
experiments can refit models quickly. Each row's features use only games whose label time < that game's T
(same as models.features / features.external / features.weather). Writes data/processed/tweak_features.parquet.
Research only; 2025 never touched (load_games drops it)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.models.folds import labelled, prediction_time
from nfl_market.models.ridge_model import WeatherRidge
from nfl_market.models.xgb_model import XGBModel

games = load_games()
lab = games[labelled(games)].sort_values(["kickoff_utc", "game_id"])
print(len(games), len(lab), lab.season.min(), lab.season.max())
m = WeatherRidge("ridge_v3")
hist = lab
rows = hist[hist.season > hist.season.min()]
t0 = time.time()
f = m._all_features(hist, rows)
print("features", f.shape, f"{time.time()-t0:.0f}s")
f.insert(0, "game_id", rows["game_id"].to_numpy())
meta = rows[["game_id","season","game_type","kickoff_utc","home_team","away_team","home_score","away_score","label_available_at_utc"]]
out = meta.merge(f, on="game_id")
out["T"] = prediction_time(rows).to_numpy()
ln = load_nflverse_lines()[["game_id","spread_line","total_line","home_moneyline","away_moneyline"]] if False else load_nflverse_lines()
out = out.merge(ln, on="game_id", how="left")
out.to_parquet(ROOT/"data/processed/tweak_features.parquet", index=False)
print(out.shape)
