# Bad-weather guard: first three hours vs whole game

Generated 2026-11-29 by `python scripts/experiments/guard_window.py` from the OOF predictions of
`weather_backtest.py --forecast` (test seasons 2019-2024, Open-Meteo day-ahead `jma_gsm` forecasts; 2025 holdout not
read). Outdoor games are flagged when forecast wind >= 15 mph or rain/snow >= 1 mm over the window. "kickoff hour +
3 h" is four hourly values, roughly the whole game.

| window | flagged games | ridge_v2 total minus actual | line minus actual | over hit rate vs line |
|---|---|---|---|---|
| kickoff hour + 2 h | 190 | 3.910 | 2.390 | 0.376 |
| kickoff hour + 3 h | 213 | 3.780 | 2.340 | 0.384 |
| flagged only by the whole-game window | 27 | 2.200 | 1.310 | 0.407 |

The whole-game window flags 27 more games. In those, the model without weather ran 2.2 points high and the over hit
41% against the line, so blocking them costs little. Prompted by week 12 of 2026, when SEA at SF and LV at CLE had
rain forecast for the second half that the three-hour window did not see.

Model inputs with the whole-game window (`weather_backtest.py --forecast --fc-hours 4`,
[weather_forecast_backtest_4h.md](weather_forecast_backtest_4h.md)): ridge_wxfc totals MAE vs ridge_v2 -0.076
[-0.137, -0.015], the same as with three hours (-0.078 [-0.137, -0.018]). Production now uses four hours for both
the guard and ridge_v3's forecast inputs.
