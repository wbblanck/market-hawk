"""Walk-forward OOF predictions for the market-anchor / totals-dispersion backtest (research only, 2026-11-29).

One model per process (run them in parallel); writes ``data/processed/anchor_oof_<model>.parquet``.
Test seasons 2015-2024 on the step-3 fold table (season walk-forward, weekly rolling origin). 2025 (holdout)
and 2026 are never read.

Models (fixed before the first scored run):

* ``ridge_v3``       production default, T = kickoff - 24h; archived day-ahead forecasts for test games from
                     2018-09 (whole-game 4 h window), recorded weather before (as ``segment_oof.py``).
* ``ridge_v3_pace``  ridge_v3 + ``features.pace.PACE_COLUMNS`` (idea #3: pace, play volume, pass rate, total SD).
* ``ridge_v3_resid`` idea #1b: ridge on ridge_v3's features plus the *opening* spread and total, target =
                     result minus the opening number (margin: actual margin - opening home margin; total: actual
                     total - opening total); prediction = opening number + predicted residual. Training rows are
                     games with an AusSportsBetting opening line from 2014 on (the first season with a real
                     open/close split). The closing line is never a feature.
* ``ridge_v2_open``  idea #1c, honest at open: ridge_v2 (no weather: no forecast exists 6 days out) with
                     T = kickoff - 6 days, so recent results, EPA and injury reports after T are not used.

    python scripts/experiments/asb_lines.py --src <file>          # opening lines (local only)
    python -m nfl_market.data.nflverse_ext --last-season 2024     # panels incl. team_game_pace
    python scripts/experiments/anchor_oof.py --model ridge_v3     # x4 models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import asb_lines
from segment_oof import archived_forecasts

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_frame, train_end
from nfl_market.models.ridge_model import (
    TARGETS,
    WeatherRidge,
    _targets,
    ridge_v2,
)
from nfl_market.models.runner import run_walkforward

OUT_DIR = ROOT / "data" / "processed"
OPEN_LEAD = pd.Timedelta(days=6)
FIRST_OPEN_SEASON = 2014
MODELS = ("ridge_v3", "ridge_v3_pace", "ridge_v3_resid", "ridge_v2_open")


def opening_lines() -> pd.DataFrame:
    """game_id -> open_margin (home expected margin, = -home handicap) and open_total, seasons 2014-2024."""
    a = asb_lines.load()
    a = a[a["season"] >= FIRST_OPEN_SEASON]
    return pd.DataFrame({"game_id": a["game_id"], "open_margin": -a["home_line_open"],
                         "open_total": a["total_open"]}).dropna().set_index("game_id")


class PaceRidge(WeatherRidge):
    def __init__(self, model_id="ridge_v3_pace", forecasts=None):
        from nfl_market.features.pace import PACE_COLUMNS

        super().__init__(model_id, forecasts)
        self.features = self.features + tuple(PACE_COLUMNS)
        self._pace_ref = None

    def _all_features(self, hist, rows):
        from nfl_market.data.nflverse_ext import load_pace_panel
        from nfl_market.features.external import default_panels
        from nfl_market.features.pace import PaceFeatures

        base = super()._all_features(hist, rows)
        if self._pace_ref is not hist:
            self._pace, self._pace_ref = PaceFeatures(hist, load_pace_panel(), default_panels()["team"]), hist
        return base.join(self._pace.features(rows))


class ResidRidge(WeatherRidge):
    """Ridge on (features + opening lines) predicting result minus the opening number."""

    OPEN_COLS = ("open_margin", "open_total")

    def __init__(self, opens: pd.DataFrame, model_id="ridge_v3_resid", forecasts=None):
        super().__init__(model_id, forecasts)
        self.opens = opens
        self.base_features = self.features
        self.features = self.features + self.OPEN_COLS

    def _all_features(self, hist, rows):
        base = super()._all_features(hist, rows)
        o = self.opens.reindex(rows["game_id"].to_numpy())
        for c in self.OPEN_COLS:
            base[c] = o[c].to_numpy(float)
        return base

    def fit(self, games):
        hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"])
        self.history_ = hist
        self.train_end_ = train_end(hist)
        rows = hist[hist["game_id"].isin(self.opens.index)]
        X = self._train_features(hist, rows)[list(self.features)]
        y = _targets(rows)
        y = {"margin": y["margin"] - X["open_margin"].to_numpy(), "total": y["total"] - X["open_total"].to_numpy()}
        seasons = rows["season"].to_numpy(int)
        complete = hist.loc[hist["game_type"] == "SB", "season"]
        val_season = int(complete.max()) if len(complete) else int(seasons.max())
        self.inner_ = self._inner(X, y, seasons, val_season)
        self.models_ = {t: self._make(t, self.inner_[t][0]).fit(X, y[t]) for t in TARGETS}
        return self

    def predict(self, games):
        from scipy.stats import norm

        X = self._all_features(self.history_, games)[list(self.features)]
        pm = X["open_margin"].to_numpy() + self.models_["margin"].predict(X)
        pt = X["open_total"].to_numpy() + self.models_["total"].predict(X)
        sm, stt = self.inner_["margin"][1], self.inner_["total"][1]
        pw = norm.cdf(pm / sm) if np.isfinite(sm) and sm > 0 else np.nan
        return prediction_frame(games, self.model_id, self.train_end_, pred_margin=pm, pred_total=pt,
                                pred_margin_sd=sm, pred_total_sd=stt, pred_home_win_prob=pw)


def build(name: str, games: pd.DataFrame):
    if name == "ridge_v2_open":
        m = ridge_v2()
        m.model_id = name
        return m
    fc = archived_forecasts(games)
    if name == "ridge_v3":
        return WeatherRidge("ridge_v3", fc)
    if name == "ridge_v3_pace":
        return PaceRidge(forecasts=fc)
    if name == "ridge_v3_resid":
        return ResidRidge(opening_lines(), forecasts=fc)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seasons", type=int, nargs="*", default=list(range(2015, 2025)))
    a = ap.parse_args()
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    if a.model == "ridge_v2_open":
        games["prediction_time_utc"] = games["kickoff_utc"] - OPEN_LEAD
    model = build(a.model, games)
    if a.model == "ridge_v3_resid":
        # the residual model needs opening lines in its training window: first test season 2016 (train 2014-15)
        a.seasons = [s for s in a.seasons if s >= FIRST_OPEN_SEASON + 2]
    preds = run_walkforward(games, [model], a.seasons, verbose=True)
    preds.attrs = {}
    out = OUT_DIR / f"anchor_oof_{a.model}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out, index=False)
    print("wrote", out, len(preds))


if __name__ == "__main__":
    main()
