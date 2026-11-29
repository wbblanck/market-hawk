# Weather backtest (exploratory)

Generated 2026-11-29 10:36 UTC by `python scripts/experiments/weather_backtest.py`. Runtime 771s. Test seasons 2015-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.

**Optimistic by construction:** the weather here is what was recorded at the game, not a forecast available at pricing time. Pre-registered settings are in the script docstring.

Coverage: {"test games": 2743, "outdoor": 1928, "outdoor with wind/temp": 1806, "outdoor with weather text": 1928, "outdoor rain/snow": 151, "outdoor wind >= 15": 207}

## Pooled, all test seasons

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_v2 | 2743 | 10.110 | 13.052 | 0.306 | 10.678 | 13.560 | 2734 | 0.631 | 0.221 |
| ridge_wx | 2743 | 10.119 | 13.050 | 0.450 | 10.631 | 13.457 | 2734 | 0.632 | 0.221 |
| xgb_v2 | 2743 | 10.142 | 13.069 | 0.530 | 10.661 | 13.564 | 2734 | 0.633 | 0.222 |
| xgb_wx | 2743 | 10.143 | 13.071 | 0.556 | 10.626 | 13.495 | 2734 | 0.633 | 0.222 |

## Paired bootstrap (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_wx | ridge_v2 | abs_total | 2743 | -0.0467 | -0.0960 | 0.0057 |
| ridge_wx | ridge_v2 | abs_margin | 2743 | 0.0082 | -0.0249 | 0.0414 |
| ridge_wx | ridge_v2 | logloss_win | 2734 | 0.0009 | -0.0011 | 0.0028 |
| xgb_wx | xgb_v2 | abs_total | 2743 | -0.0348 | -0.0740 | 0.0058 |
| xgb_wx | xgb_v2 | abs_margin | 2743 | 0.0014 | -0.0163 | 0.0184 |
| xgb_wx | xgb_v2 | logloss_win | 2734 | 0.0001 | -0.0009 | 0.0012 |
| ridge_wx | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 207 | -0.2104 | -0.5384 | 0.1159 |
| xgb_wx | xgb_v2 | abs_total (outdoor, wind >= 15 only) | 207 | -0.0611 | -0.3443 | 0.2315 |

## Totals bias and MAE by recorded weather (bias = mean of prediction - actual)

| bucket | games | line_bias | line_mae | ridge_v2_bias | ridge_v2_mae | ridge_wx_bias | ridge_wx_mae | xgb_v2_bias | xgb_v2_mae | xgb_wx_bias | xgb_wx_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|
| indoor / retractable | 815 | -1.40 | 10.85 | -1.31 | 11.06 | -0.87 | 11.05 | -2.16 | 11.06 | -1.58 | 11.06 |
| outdoor, wind < 10 | 1177 | -0.86 | 10.67 | -1.08 | 10.87 | -0.69 | 10.82 | -1.23 | 10.84 | -1.01 | 10.83 |
| outdoor, wind 10-14 | 422 | 1.49 | 9.32 | 1.83 | 9.62 | 1.33 | 9.56 | 1.76 | 9.59 | 1.10 | 9.46 |
| outdoor, wind >= 15 | 207 | 2.11 | 10.15 | 3.07 | 10.84 | 0.97 | 10.63 | 2.69 | 10.78 | 1.06 | 10.72 |
| outdoor, rain/snow | 151 | 4.11 | 9.85 | 5.44 | 10.59 | 3.56 | 10.03 | 5.35 | 10.64 | 4.42 | 10.14 |
| outdoor, temp <= 32 F | 123 | 0.91 | 10.22 | 2.32 | 10.63 | 1.94 | 10.45 | 2.45 | 10.52 | 2.03 | 10.41 |

## Totals beyond the line

Regression of (total - total_line) on (pred_total - total_line), nflverse total_line (close-like, capture time unknown). O/U hit counts games where the model differs from the line by >= 1.5 points, pushes excluded.

| model_id | n | slope | slope_se | t | ou_n_(|diff|>=1.5) | ou_hit | ou_p_vs_50% |
|---|---|---|---|---|---|---|---|
| ridge_v2 | 2743 | -0.117 | 0.096 | -1.215 | 1503 | 0.493 | 0.606 |
| ridge_wx | 2743 | 0.076 | 0.092 | 0.830 | 1533 | 0.515 | 0.240 |
| xgb_v2 | 2743 | -0.043 | 0.089 | -0.481 | 1599 | 0.508 | 0.548 |
| xgb_wx | 2743 | 0.069 | 0.091 | 0.761 | 1597 | 0.511 | 0.395 |

## Does the line already price weather? (outdoor test games, OLS, HC0 SE in brackets)

Coefficients per unit: wind per mph, wind_10 per mph above 10, cold per degree below 40 F, precip rain/snow flag. A coefficient near zero in the last row means the line already prices that factor.

| outcome | n | wind | wind_10 | cold | precip |
|---|---|---|---|---|---|
| total_line (what the line does) | 1806 | -0.09 (0.04) | +0.06 (0.06) | -0.07 (0.02) | -1.53 (0.38) |
| actual total | 1806 | -0.40 (0.13) | +0.24 (0.19) | -0.09 (0.07) | -5.68 (1.15) |
| total - total_line (line's miss) | 1806 | -0.32 (0.12) | +0.18 (0.18) | -0.02 (0.07) | -4.15 (1.07) |

| wind_mph | games | mean_line | mean_total | mean_miss | under_rate |
|---|---|---|---|---|---|
| <10 | 1177 | 45.02 | 45.88 | 0.86 | 0.48 |
| 10-14 | 422 | 44.38 | 42.89 | -1.49 | 0.60 |
| 15-19 | 164 | 44.28 | 41.48 | -2.80 | 0.59 |
| >=20 | 43 | 43.83 | 44.35 | 0.52 | 0.48 |
