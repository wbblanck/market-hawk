"""Game-weather features for ``ridge_v3`` (feature registry v3, approved by Will 2026-11-29).

Five game-level columns; dome and retractable-roof games (and neutral fills) get the value in brackets:

=============  =================================================================================  =====
wx_outdoor     1 for outdoor stadiums (``nfl_market.data.stadiums.venue_kind``: nflverse ``roof``    [0]
               "outdoors", or a stadium on the open-air list; a blank roof is settled by the stadium lists,
               and a blank roof at a stadium on neither list is unknown: all five columns NaN)
wx_wind        wind, mph                                                                          [0]
wx_wind_10     max(wind - 10, 0)                                                                  [0]
wx_cold        max(40 - temperature F, 0)                                                         [0]
wx_precip      1 if rain or snow                                                                  [0]
=============  =================================================================================  =====

Two sources, chosen per row:

* **Training rows and backtests: recorded weather.** nflverse ``games.csv`` ``temp`` / ``wind`` and the
  play-by-play ``weather`` text (rain/snow words, ignoring "chance of"), from the ``game_weather`` panel of
  ``nfl_market.data.nflverse_ext``. Outdoor games without a record are NaN (median-imputed with an indicator).
  Recorded weather is observed at the game, so walk-forward test rows that use it are optimistic.
* **Live predictions: the stadium forecast** (``nfl_market.data.weather.game_forecasts``), averaged over
  kickoff .. kickoff + 3 h (the whole game); rain/snow = forecast precipitation >= 1.0 mm. Pass it with
  ``WeatherFeatures(forecasts=...)`` / ``ridge_v3(forecasts=...)``; it overrides the recorded value for those
  games. An outdoor game with neither is NaN.

Backtest (``docs/results/experiments/weather_forecast_backtest.md``): trained on recorded weather and
predicted with archived day-ahead forecasts, totals MAE improved by 0.078 [0.018, 0.137] points over ridge_v2
in 2019-2024, as much as with recorded weather. Margin and win probability were unchanged.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from nfl_market.data.stadiums import venue_kind

WEATHER_COLUMNS: tuple[str, ...] = ("wx_outdoor", "wx_wind", "wx_wind_10", "wx_cold", "wx_precip")
PRECIP = re.compile(r"rain|snow|shower|drizzle|sleet|flurr", re.I)
NOT_PRECIP = re.compile(r"chance|no rain|0 ?%|0 percent", re.I)
FORECAST_PRECIP_MM = 1.0


def precip_flag(text: pd.Series) -> pd.Series:
    """1.0 / 0.0 from nflverse play-by-play weather text ("Rain Temp: 45 F ..."); NaN when blank."""
    t = text.fillna("").astype(str)
    cond = t.str.split(r"Temp|Humidity|Wind", n=1, regex=True).str[0]
    flag = cond.str.contains(PRECIP) & ~cond.str.contains(NOT_PRECIP)
    return flag.astype(float).where(t.ne(""), np.nan)


def _frame(index, outdoor, wind, temp, precip, unknown=None) -> pd.DataFrame:
    outdoor = np.asarray(outdoor, bool)
    wind, temp, precip = (np.asarray(x, float) for x in (wind, temp, precip))
    out = pd.DataFrame({
        "wx_outdoor": outdoor.astype(float),
        "wx_wind": np.where(outdoor, wind, 0.0),
        "wx_wind_10": np.where(outdoor, np.maximum(wind - 10, 0), 0.0),
        "wx_cold": np.where(outdoor, np.maximum(40 - temp, 0), 0.0),
        "wx_precip": np.where(outdoor, precip, 0.0),
    }, index=index)
    if unknown is not None and np.any(unknown):
        out.loc[np.asarray(unknown, bool)] = np.nan   # roof and stadium unknown: not assumed indoors
    return out


def recorded_table(raw_games: pd.DataFrame, weather_text: pd.DataFrame | None) -> pd.DataFrame:
    """game_id -> recorded weather features. ``raw_games``: nflverse games.csv rows (roof, stadium_id, temp, wind)."""
    g = raw_games[["game_id", "roof", "stadium_id", "temp", "wind"]].drop_duplicates("game_id")
    if weather_text is not None and len(weather_text):
        g = g.merge(weather_text[["game_id", "weather"]].drop_duplicates("game_id"), on="game_id", how="left")
    else:
        g = g.assign(weather=np.nan)
    kind = pd.Series([venue_kind(s, r) for s, r in zip(g["stadium_id"], g["roof"])], index=g.index)
    return _frame(g["game_id"].to_numpy(), kind.eq("outdoor").to_numpy(), pd.to_numeric(g["wind"], errors="coerce"),
                  pd.to_numeric(g["temp"], errors="coerce"), precip_flag(g["weather"]),
                  unknown=kind.eq("unknown").to_numpy())


def forecast_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """game_id -> forecast weather features from ``data.weather.game_forecasts`` output (rows with a forecast)."""
    f = forecasts[forecasts["fc_wind_mph"].notna() | ~forecasts["outdoor"].astype(bool)]
    prec = np.where(f["fc_precip_mm"].notna(), (f["fc_precip_mm"] >= FORECAST_PRECIP_MM).astype(float), np.nan)
    return _frame(f["game_id"].to_numpy(), f["outdoor"].astype(bool).to_numpy(), f["fc_wind_mph"],
                  f["fc_temp_f"], prec)


class WeatherFeatures:
    """Weather columns for game rows: forecast where supplied, else recorded."""

    def __init__(self, recorded: pd.DataFrame | None = None, forecasts: pd.DataFrame | None = None):
        self.recorded = recorded if recorded is not None else default_recorded()
        self.forecast = forecast_table(forecasts) if forecasts is not None and len(forecasts) else None

    def features(self, rows: pd.DataFrame) -> pd.DataFrame:
        ids = rows["game_id"].to_numpy()
        out = self.recorded.reindex(ids)
        if self.forecast is not None:
            fc = self.forecast.reindex(ids)
            has = fc["wx_outdoor"].notna().to_numpy()
            out.loc[has] = fc.loc[has].to_numpy()
        out.index = rows.index
        return out[list(WEATHER_COLUMNS)].astype(float)


_RECORDED: pd.DataFrame | None = None


def default_recorded() -> pd.DataFrame:
    """Recorded table from the cached nflverse games.csv and the play-by-play weather panel (loaded once)."""
    global _RECORDED
    if _RECORDED is None:
        from nfl_market.data.games import _read_raw
        from nfl_market.data.nflverse_ext import load_weather_panel
        from nfl_market.holdout import exclude_holdout

        _RECORDED = recorded_table(exclude_holdout(_read_raw(None)), load_weather_panel())
    return _RECORDED


def set_recorded(table: pd.DataFrame | None) -> None:
    """Override (tests) or reset the cached recorded table."""
    global _RECORDED
    _RECORDED = table
