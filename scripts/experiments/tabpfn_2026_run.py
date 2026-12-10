"""TabPFN v2 predictions for the finished 2026 games (weeks 1-13), same protocol as PR 25's tabpfn_backtest.py.

One fit for the 2026 season on the 8 seasons 2017-2024 (2025 is the locked holdout and is never read), 4 estimators, ridge_v3
feature set, features as-of T = kickoff - 24h, forecast weather for the 2026 test rows, recorded weather for training rows.
Fit once, not weekly (so it does not see 2026 results as the season goes on).

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_2026_run.py   # -> data/processed/tabpfn_2026.parquet
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd

import weather_backtest as wb
from segment_oof import archived_forecasts

from nfl_market.data.games import load_games
from nfl_market.models.folds import labelled, prediction_frame
from nfl_market.models.ridge_model import TARGETS, _targets, ridge_v3

SEED = 20261202


def main() -> None:
    wb.FC_DIR = ROOT / "data" / "raw" / "forecasts_2026"
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    games = load_games(include_weather=True)
    games = games[(games.season <= 2024) | ((games.season == 2026) & games.home_score.notna())].reset_index(drop=True)
    assert not (games.season == 2025).any()
    hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    first = int(hist.season.min())
    rows = hist[hist.season > first]
    fc = archived_forecasts(games[games.season == 2026])
    m_tr, m_te = ridge_v3(), ridge_v3(forecasts=fc)
    X_tr_all = m_tr._all_features(hist, rows); X_tr_all.index = rows.game_id.to_numpy()
    X_te_all = m_te._all_features(hist, rows); X_te_all.index = rows.game_id.to_numpy()
    tr = rows[(rows.season >= 2017) & (rows.season <= 2024)]
    te = rows[rows.season == 2026]
    feats = list(m_tr.features)
    Xtr, Xte = X_tr_all.loc[tr.game_id, feats].to_numpy(float), X_te_all.loc[te.game_id, feats].to_numpy(float)
    y = _targets(tr); preds = {}
    for t in TARGETS:
        t0 = time.time()
        reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=SEED, n_estimators=4)
        reg.fit(Xtr, np.asarray(y[t], float))
        preds[t] = reg.predict(Xte, output_type="mean")
        print(t, "n_train", len(Xtr), "n_test", len(Xte), f"{time.time() - t0:.0f}s", flush=True)
    out = prediction_frame(te, "tabpfn_v2", tr["label_available_at_utc"].max(), pred_margin=preds["margin"], pred_total=preds["total"])
    out.attrs = {}
    out.to_parquet(ROOT / "data" / "processed" / "tabpfn_2026.parquet", index=False)
    print("wrote", len(out), out.season.unique(), flush=True)


if __name__ == "__main__":
    main()
