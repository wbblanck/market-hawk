"""Backfill of the totals-blend test on the 2026 games already played (experiment 20261210-blend-2026-backfill-01).

ridge_v3, xgb_v3 and their equal-weight blend, walk-forward by week through 2026 (training on 1999-2024 plus completed
2026 games), test rows scored with the archived day-ahead Open-Meteo forecast. Compared with the nflverse closing total.

    python -m nfl_market.data.nflverse_ext --last-season 2026
    python scripts/experiments/blend_2026_backfill.py
Needs data/raw/forecasts_2026/<stadium_id>.json.gz (previous-runs-api, model jma_gsm, *_previous_day1, UTC).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import weather_backtest as wb
from segment_oof import archived_forecasts

from nfl_market.data.games import _read_raw, load_games
from nfl_market.models.ridge_model import ridge_v3
from nfl_market.models.runner import run_walkforward
from nfl_market.models.xgb_model import xgb_v3

OUT = ROOT / "data" / "processed" / "blend_2026_backfill.parquet"
REPORT = ROOT / "docs" / "results" / "blend_2026_backfill.md"


def boot(x: np.ndarray, cl: np.ndarray, B=4000, seed=0):
    u = np.unique(cl)
    s = np.array([x[cl == c].sum() for c in u]); n = np.array([(cl == c).sum() for c in u])
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(u), (B, len(u)))
    r = s[i].sum(1) / n[i].sum(1)
    return np.percentile(r, [2.5, 97.5])


def payout(price):
    p = np.where(np.isnan(price), -110.0, price)
    return np.where(p > 0, p / 100.0, 100.0 / -p)


def main() -> None:
    wb.FC_DIR = ROOT / "data" / "raw" / "forecasts_2026"
    games = load_games()
    fin = games["home_score"].notna()
    games = games[(games.season < 2026) | ((games.season == 2026) & fin)].reset_index(drop=True)
    assert (games.season == 2026).sum() > 0
    fc = archived_forecasts(games[games.season == 2026])
    print(f"archived forecasts for {len(fc)} outdoor 2026 games; {int((games.season == 2026).sum())} final 2026 games", flush=True)
    preds = run_walkforward(games, [ridge_v3(forecasts=fc), xgb_v3(forecasts=fc)], [2026], verbose=True)
    preds.attrs = {}
    preds.to_parquet(OUT, index=False)
    print("wrote", OUT, len(preds))


if __name__ == "__main__":
    main()
