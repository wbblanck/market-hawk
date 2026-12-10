"""TabPFN v2 on the ridge_v3 feature set (forward tracker; research and paper only).

Same protocol as the TabPFN backtests (PR 25, ``scripts/experiments/tabpfn_2026_run.py`` and ``tabpfn_weekly_run.py``):
ridge_v3 features as of T = kickoff - 24h, recorded weather for training rows and the stadium forecast for the games
being predicted, 4 estimators, CPU, seed 20261202, one regressor per target (margin, total), mean prediction.

``fit`` only builds the training features. ``predict`` takes the training window from ``train_seasons`` (a fixed
range, the once-a-season variant ``tabpfn_v2``: 2017-2024) or, by default, the eight seasons before the season of the
games being predicted plus that season's labelled games (the weekly-refit variant ``tabpfn_v2_wk``). TabPFN learns in
context, so every ``predict`` call is a fresh fit on the chosen window.

Needs ``pip install tabpfn==10.3.0`` and the Hugging Face weights (Apache-2 licence for v2).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from nfl_market.models.folds import labelled, prediction_frame, train_end
from nfl_market.models.ridge_model import TARGETS, WeatherRidge, _targets

SEED = 20261202


class TabPFNModel(WeatherRidge):
    def __init__(self, model_id: str = "tabpfn_v2_wk", train_seasons: tuple[int, int] | None = None,
                 window: int = 8, n_estimators: int = 4, forecasts: pd.DataFrame | None = None):
        super().__init__(model_id, forecasts)
        self.train_seasons = train_seasons
        self.window = window
        self.n_estimators = n_estimators

    def fit(self, games: pd.DataFrame) -> "TabPFNModel":
        hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"])
        self.history_ = hist
        self.train_end_ = train_end(hist)
        self.rows_ = hist[hist["season"] > hist["season"].min()]
        self.X_ = self._train_features(hist, self.rows_)[list(self.features)]
        return self

    def predict(self, games: pd.DataFrame, model_id: str | None = None,
                train_seasons: tuple[int, int] | None = None) -> pd.DataFrame:
        os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        rng = train_seasons or self.train_seasons
        season = int(games["season"].max())
        lo, hi = rng if rng else (season - self.window, 10_000)
        sel = ((self.rows_["season"] >= lo) & (self.rows_["season"] <= hi)).to_numpy()
        if sel.sum() < 500:
            raise ValueError(f"only {int(sel.sum())} training rows for seasons {lo}-{hi}")
        Xtr = self.X_[sel].to_numpy(float)
        ytr = _targets(self.rows_[sel])
        Xte = self._all_features(self.history_, games)[list(self.features)].to_numpy(float)
        preds = {}
        for t in TARGETS:
            reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=SEED,
                                                              n_estimators=self.n_estimators)
            reg.fit(Xtr, np.asarray(ytr[t], float))
            preds[t] = reg.predict(Xte, output_type="mean")
        p = prediction_frame(games, model_id or self.model_id, self.train_end_,
                             pred_margin=preds["margin"], pred_total=preds["total"])
        p.attrs = {}
        return p
