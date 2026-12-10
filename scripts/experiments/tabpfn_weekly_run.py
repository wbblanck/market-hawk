"""TabPFN v2 refit every week (descriptive; 2025 never read).

Same features as tabpfn_2026_run.py / PR 25 (ridge_v3 feature set, T = kickoff - 24h, 4 estimators, CPU). For each test week the model is
refit on every labelled game from the previous 8 seasons plus the current season's games whose labels are available before that week
(the season_folds/week_origins rule), then predicts that week. 2026 test rows use archived forecast weather, earlier seasons use recorded weather
(as the other backtest rows do).

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_weekly_run.py 2026   # or 2021 2022 ...
    -> data/processed/tabpfn_weekly_<season>.parquet (model_id tabpfn_v2_wk)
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
from nfl_market.models.folds import labelled, prediction_frame, season_folds, week_origins
from nfl_market.models.ridge_model import TARGETS, _targets, ridge_v3

SEED = 20261202


def main(S: int) -> None:
    wb.FC_DIR = ROOT / "data" / "raw" / "forecasts_2026"
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    assert S != 2025
    games = load_games(include_weather=True)
    keep = (games.season <= S) & (games.season != 2025)
    games = games[keep & ((games.season < 2026) | games.home_score.notna())].reset_index(drop=True)
    assert not (games.season == 2025).any()
    hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    first = int(hist.season.min()); rows = hist[hist.season > first]
    m_tr = ridge_v3()
    X_tr = m_tr._all_features(hist, rows); X_tr.index = rows.game_id.to_numpy()
    if S == 2026:
        fc = archived_forecasts(games[games.season == 2026])
        X_te = ridge_v3(forecasts=fc)._all_features(hist, rows); X_te.index = rows.game_id.to_numpy()
    else:
        X_te = X_tr
    ysr = pd.DataFrame(_targets(rows)); ysr.index = rows.game_id.to_numpy()
    feats = list(m_tr.features)
    fold = season_folds(games, [S])[0]
    out = []
    for o in week_origins(games, fold):
        tr_ids = [g for g in rows.game_id if g in o.train_game_ids and int(rows.set_index("game_id").loc[g, "season"]) >= S - 8]
        te = rows[rows.game_id.isin(o.test_game_ids)]
        if te.empty: continue
        Xtr, Xte = X_tr.loc[tr_ids, feats].to_numpy(float), X_te.loc[te.game_id, feats].to_numpy(float)
        preds = {}; t0 = time.time()
        for t in TARGETS:
            reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=SEED, n_estimators=4)
            reg.fit(Xtr, ysr.loc[tr_ids, t].to_numpy(float))
            preds[t] = reg.predict(Xte, output_type="mean")
        out.append(prediction_frame(te, "tabpfn_v2_wk", o.train_end_utc, pred_margin=preds["margin"], pred_total=preds["total"]))
        print(f"{S} week {o.week}: n_train {len(tr_ids)} n_test {len(te)} {time.time() - t0:.0f}s", flush=True)
        pd.concat(out, ignore_index=True).assign().to_parquet(ROOT / "data" / "processed" / f"tabpfn_weekly_{S}.parquet", index=False)
    print("done", S, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
