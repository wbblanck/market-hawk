"""Walk-forward out-of-fold ridge_v3 predictions for the segment search (research only, 2026-11-29).

Test seasons 2015-2024 on the step-3 fold table (season walk-forward, weekly rolling origin, T = kickoff - 24h).
2025 (holdout) and 2026 are never read. ridge_v3 is the production default: training rows use recorded weather;
test games from 2018-09 on use the archived day-ahead Open-Meteo forecast (jma_gsm, whole-game 4-hour window,
the live rule), earlier test games fall back to recorded weather (optimistic, as in the PR 14 backtest).

    python -m nfl_market.data.nflverse_ext --last-season 2024
    python scripts/experiments/segment_oof.py          # -> data/processed/segment_oof_predictions.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import weather_backtest as wb

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.ridge_model import ridge_v3
from nfl_market.models.runner import run_walkforward

OUT = ROOT / "data" / "processed" / "segment_oof_predictions.parquet"
OUT_FC = ROOT / "data" / "processed" / "segment_forecast_weather.parquet"


def archived_forecasts(games: pd.DataFrame) -> pd.DataFrame:
    """Archived day-ahead forecasts in ``data.weather.game_forecasts`` shape (games with a forecast only)."""
    wb.set_fc_hours(4)
    f = wb.forecast_features(games)
    out = pd.DataFrame({"game_id": f.index, "outdoor": f["wx_outdoor"].eq(1).to_numpy(),
                        "fc_wind_mph": f["wx_wind"].to_numpy(float),
                        "fc_temp_f": (40 - f["wx_cold"]).where(f["wx_cold"] > 0, 60.0).to_numpy(float),
                        "fc_precip_mm": f["wx_precip"].to_numpy(float)})
    return out[out.outdoor & out.fc_wind_mph.notna()].reset_index(drop=True)


def main() -> None:
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    fc = archived_forecasts(games)
    # temperature: only "degrees below 40" is used by the model, so warmer forecasts map to 60 F (cold = 0)
    print(f"archived forecasts for {len(fc)} outdoor games", flush=True)
    preds = run_walkforward(games, [ridge_v3(forecasts=fc)], list(range(2015, 2025)), verbose=True)
    preds.attrs = {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT, index=False)
    fc.to_parquet(OUT_FC, index=False)
    print("wrote", OUT, len(preds))


if __name__ == "__main__":
    main()
