"""XGBoost margin and total (rung 3) on point-in-time features.

Hyperparameters fixed a priori from wbblanck/nfl-betting-model ``src/nflbet/ats/xgb.py``
PARAMS (pre-registered in its ``docs/batch4_preregistration.md``): squared error,
max_depth 3, eta 0.03, subsample 0.8, colsample_bytree 0.8, min_child_weight 20,
lambda 1, seed 0, and 100 trees (the count that repo chose by leave-one-season-out
MAE on 2016-2021 and froze in ``data/backtests/batch4_model.json``; V5 caveat: test
folds 2016-2021 are not nested for the tree count). Features: ``features.XGB_FEATURES``
(their list minus QB; points-based stand-ins for EPA). Missing values stay NaN (XGBoost's
native missing-value split). No early stopping. Refit every week. The inner
season split (seasons < V -> V, V = last complete training season) is used only
to estimate the out-of-sample residual SD for ``pred_*_sd`` and
``pred_home_win_prob``.
"""
from __future__ import annotations

from nfl_market.models.features import XGB_FEATURES
from nfl_market.models.ridge_model import FeatureModel

XGB_PARAMS = dict(n_estimators=100, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=20, reg_lambda=1.0, tree_method="hist", random_state=0, n_jobs=1,
                  objective="reg:squarederror")


class XGBModel(FeatureModel):
    features = XGB_FEATURES

    def __init__(self, params: dict | None = None, model_id: str = "xgb_v1", extra: tuple[str, ...] = ()):
        super().__init__()
        self.params = dict(XGB_PARAMS, **(params or {}))
        self.model_id = model_id
        self.extra = tuple(extra)
        self.features = tuple(XGB_FEATURES) + self.extra

    def _make(self, target, hp):
        from xgboost import XGBRegressor

        return XGBRegressor(**self.params)


def xgb_v2() -> XGBModel:
    """``xgb_v2``: xgb_v1 (same a-priori settings) plus nflverse EPA and pre-game QB status."""
    from nfl_market.features.external import EXTERNAL_COLUMNS

    return XGBModel(model_id="xgb_v2", extra=EXTERNAL_COLUMNS)


class WeatherXGB(XGBModel):
    """XGBoost on the xgb_v2 features plus the five weather columns (same weather source rules as ridge_v3).

    Training rows use recorded weather. Predicted games use ``forecasts`` (``data.weather.game_forecasts`` output)
    where given, else recorded weather (walk-forward backtests: optimistic), else NaN.
    """

    def __init__(self, model_id: str = "xgb_v3", params: dict | None = None, forecasts=None):
        from nfl_market.features.external import EXTERNAL_COLUMNS
        from nfl_market.features.weather import WEATHER_COLUMNS

        super().__init__(params=params, model_id=model_id, extra=EXTERNAL_COLUMNS)
        self.features = self.features + tuple(WEATHER_COLUMNS)
        self.forecasts = forecasts
        self._wx = None

    def _make(self, target, hp):
        from xgboost import XGBRegressor

        params = dict(self.params)
        if params.get("objective") == "reg:pseudohubererror":
            # pseudo-Huber starts from base_score and has bounded gradients: from the default 0.5 it cannot reach a
            # total near 45 in 100 small steps (smoke test 2022: predictions ~720). Start at the a-priori league
            # averages instead (total 45, home margin 2); not tuned on results. Deviation logged in the experiment.
            params["base_score"] = 45.0 if target == "total" else 2.0
        return XGBRegressor(**params)

    def _weather(self):
        if self._wx is None:
            from nfl_market.features.weather import WeatherFeatures

            self._wx = WeatherFeatures(forecasts=self.forecasts)
        return self._wx

    def set_forecasts(self, forecasts) -> "WeatherXGB":
        self.forecasts, self._wx = forecasts, None
        return self

    def _all_features(self, hist, rows):
        return super()._all_features(hist, rows).join(self._weather().features(rows))

    def _train_features(self, hist, rows):
        # training rows never take a forecast: a forecast is only for games not yet played
        saved, self._wx = self.forecasts, None
        self.forecasts = None
        try:
            return super()._train_features(hist, rows)
        finally:
            self.forecasts, self._wx = saved, None


def xgb_v3(forecasts=None) -> WeatherXGB:
    """``xgb_v3``: xgb_v2 plus game weather. Prices the over/unders of the picks page (``price_slate.py``)."""
    return WeatherXGB("xgb_v3", forecasts=forecasts)
