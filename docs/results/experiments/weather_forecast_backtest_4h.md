# Weather backtest (exploratory)

Generated 2026-11-29 19:25 UTC by `python scripts/experiments/weather_backtest.py`. Runtime 754s. Test seasons 2019-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.

**Optimistic by construction:** the weather here is what was recorded at the game, not a forecast available at pricing time. Pre-registered settings are in the script docstring.

Coverage: {"test games": 1675, "outdoor": 1131, "outdoor with wind/temp": 1010, "outdoor with weather text": 1131, "outdoor rain/snow": 94, "outdoor wind >= 15": 123}

## Pooled, all test seasons

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_fc | 1675 | 10.169 | 13.105 | 0.274 | 10.547 | 13.337 | 1670 | 0.634 | 0.221 |
| ridge_v2 | 1675 | 10.182 | 13.117 | 0.479 | 10.590 | 13.397 | 1670 | 0.635 | 0.222 |
| ridge_wx | 1675 | 10.190 | 13.113 | 0.707 | 10.518 | 13.302 | 1670 | 0.636 | 0.222 |
| ridge_wxfc | 1675 | 10.177 | 13.107 | 0.658 | 10.514 | 13.301 | 1670 | 0.635 | 0.222 |
| xgb_v2 | 1675 | 10.213 | 13.145 | 0.677 | 10.596 | 13.421 | 1670 | 0.637 | 0.223 |
| xgb_wx | 1675 | 10.206 | 13.136 | 0.721 | 10.534 | 13.317 | 1670 | 0.637 | 0.223 |
| xgb_wxfc | 1675 | 10.209 | 13.146 | 0.693 | 10.528 | 13.311 | 1670 | 0.637 | 0.223 |

## Paired bootstrap (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_wx | ridge_v2 | abs_total | 1675 | -0.0725 | -0.1342 | -0.0118 |
| ridge_wx | ridge_v2 | abs_margin | 1675 | 0.0082 | -0.0434 | 0.0640 |
| ridge_wx | ridge_v2 | logloss_win | 1670 | 0.0008 | -0.0023 | 0.0039 |
| ridge_wxfc | ridge_v2 | abs_total | 1675 | -0.0759 | -0.1371 | -0.0150 |
| ridge_wxfc | ridge_v2 | abs_margin | 1675 | -0.0048 | -0.0501 | 0.0464 |
| ridge_wxfc | ridge_v2 | logloss_win | 1670 | 0.0003 | -0.0027 | 0.0031 |
| ridge_fc | ridge_v2 | abs_total | 1675 | -0.0432 | -0.1057 | 0.0180 |
| ridge_fc | ridge_v2 | abs_margin | 1675 | -0.0129 | -0.0566 | 0.0296 |
| ridge_fc | ridge_v2 | logloss_win | 1670 | -0.0013 | -0.0037 | 0.0012 |
| xgb_wx | xgb_v2 | abs_total | 1675 | -0.0618 | -0.1127 | -0.0075 |
| xgb_wx | xgb_v2 | abs_margin | 1675 | -0.0077 | -0.0308 | 0.0151 |
| xgb_wx | xgb_v2 | logloss_win | 1670 | -0.0003 | -0.0017 | 0.0011 |
| xgb_wxfc | xgb_v2 | abs_total | 1675 | -0.0678 | -0.1173 | -0.0201 |
| xgb_wxfc | xgb_v2 | abs_margin | 1675 | -0.0046 | -0.0256 | 0.0165 |
| xgb_wxfc | xgb_v2 | logloss_win | 1670 | 0.0003 | -0.0010 | 0.0015 |
| ridge_wxfc | ridge_wx | abs_total | 1675 | -0.0035 | -0.0519 | 0.0407 |
| ridge_wxfc | ridge_wx | abs_margin | 1675 | -0.0130 | -0.0361 | 0.0097 |
| ridge_wxfc | ridge_wx | logloss_win | 1670 | -0.0006 | -0.0019 | 0.0007 |
| ridge_wx | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.2580 | -0.6889 | 0.1858 |
| ridge_wxfc | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.2980 | -0.6449 | 0.0315 |
| ridge_fc | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.5037 | -0.8384 | -0.1921 |
| xgb_wx | xgb_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.1427 | -0.5353 | 0.2379 |
| xgb_wxfc | xgb_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.1089 | -0.3999 | 0.1904 |
| ridge_wxfc | ridge_wx | abs_total (outdoor, wind >= 15 only) | 123 | -0.0400 | -0.3863 | 0.3028 |

## Totals bias and MAE by recorded weather (bias = mean of prediction - actual)

| bucket | games | line_bias | line_mae | ridge_fc_bias | ridge_fc_mae | ridge_v2_bias | ridge_v2_mae | ridge_wx_bias | ridge_wx_mae | ridge_wxfc_bias | ridge_wxfc_mae | xgb_v2_bias | xgb_v2_mae | xgb_wx_bias | xgb_wx_mae | xgb_wxfc_bias | xgb_wxfc_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| indoor / retractable | 544 | -2.17 | 10.92 | -1.46 | 11.08 | -1.96 | 11.09 | -1.37 | 11.00 | -1.37 | 11.00 | -2.85 | 11.11 | -2.23 | 11.06 | -2.23 | 11.06 |
| outdoor, wind < 10 | 637 | -0.75 | 10.43 | -0.20 | 10.60 | -0.66 | 10.64 | -0.18 | 10.62 | -0.36 | 10.58 | -0.76 | 10.61 | -0.51 | 10.61 | -0.46 | 10.54 |
| outdoor, wind 10-14 | 250 | 1.46 | 9.35 | 1.78 | 9.78 | 2.10 | 9.70 | 1.54 | 9.58 | 1.75 | 9.71 | 2.08 | 9.71 | 1.30 | 9.54 | 1.75 | 9.60 |
| outdoor, wind >= 15 | 123 | 1.39 | 9.94 | 1.89 | 10.27 | 3.03 | 10.77 | 0.81 | 10.51 | 1.84 | 10.47 | 2.64 | 10.79 | 0.97 | 10.65 | 1.61 | 10.68 |
| outdoor, rain/snow | 94 | 4.15 | 9.89 | 4.13 | 10.14 | 5.84 | 10.76 | 3.82 | 10.10 | 4.52 | 10.39 | 5.97 | 10.86 | 4.65 | 10.13 | 5.20 | 10.46 |
| outdoor, temp <= 32 F | 69 | -1.09 | 8.96 | -0.24 | 9.43 | 0.67 | 9.45 | 0.03 | 9.19 | 0.41 | 9.34 | 0.84 | 9.31 | 0.26 | 9.16 | 0.67 | 9.40 |

## Totals beyond the line

Regression of (total - total_line) on (pred_total - total_line), nflverse total_line (close-like, capture time unknown). O/U hit counts games where the model differs from the line by >= 1.5 points, pushes excluded.

| model_id | n | slope | slope_se | t | ou_n_(|diff|>=1.5) | ou_hit | ou_p_vs_50% |
|---|---|---|---|---|---|---|---|
| ridge_fc | 1675 | 0.053 | 0.119 | 0.448 | 933 | 0.508 | 0.647 |
| ridge_v2 | 1675 | -0.063 | 0.121 | -0.522 | 900 | 0.493 | 0.714 |
| ridge_wx | 1675 | 0.119 | 0.121 | 0.987 | 932 | 0.520 | 0.226 |
| ridge_wxfc | 1675 | 0.119 | 0.121 | 0.982 | 945 | 0.526 | 0.118 |
| xgb_v2 | 1675 | 0.000 | 0.109 | 0.002 | 960 | 0.517 | 0.317 |
| xgb_wx | 1675 | 0.155 | 0.114 | 1.354 | 956 | 0.515 | 0.383 |
| xgb_wxfc | 1675 | 0.150 | 0.114 | 1.317 | 961 | 0.525 | 0.121 |

## Does the line already price weather? (outdoor test games, OLS, HC0 SE in brackets)

Coefficients per unit: wind per mph, wind_10 per mph above 10, cold per degree below 40 F, precip rain/snow flag. A coefficient near zero in the last row means the line already prices that factor.

| outcome | n | wind | wind_10 | cold | precip |
|---|---|---|---|---|---|
| total_line (what the line does) | 1010 | -0.06 (0.05) | +0.03 (0.08) | -0.06 (0.03) | -1.78 (0.56) |
| actual total | 1010 | -0.19 (0.17) | +0.00 (0.31) | -0.03 (0.08) | -6.00 (1.53) |
| total - total_line (line's miss) | 1010 | -0.14 (0.17) | -0.03 (0.29) | +0.03 (0.08) | -4.22 (1.42) |

| wind_mph | games | mean_line | mean_total | mean_miss | under_rate |
|---|---|---|---|---|---|
| <10 | 637 | 44.83 | 45.58 | 0.75 | 0.49 |
| 10-14 | 250 | 44.31 | 42.85 | -1.46 | 0.61 |
| 15-19 | 97 | 44.08 | 42.29 | -1.79 | 0.59 |
| >=20 | 26 | 44.37 | 44.46 | 0.10 | 0.42 |

## Forecast vs recorded weather (test games)

{"outdoor games with both": 1010, "corr(forecast wind, recorded wind)": 0.567, "mean recorded wind": 8.52, "mean forecast wind": 7.47, "forecast rain/snow share": 0.129, "recorded rain/snow share": 0.082, "both rain/snow": 59}

## Bootstrap on games with forecast wind >= 15 mph

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_wx | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 83 | -0.3079 | -0.7370 | 0.1296 |
| ridge_wxfc | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 83 | -0.3919 | -0.9368 | 0.1801 |
| ridge_fc | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 83 | -0.2920 | -0.8132 | 0.2515 |
| xgb_wx | xgb_v2 | abs_total (FORECAST wind >= 15 only) | 83 | -0.4103 | -0.8370 | -0.0326 |
| xgb_wxfc | xgb_v2 | abs_total (FORECAST wind >= 15 only) | 83 | -0.2329 | -0.6749 | 0.2447 |
| ridge_wxfc | ridge_wx | abs_total (FORECAST wind >= 15 only) | 83 | -0.0840 | -0.4968 | 0.3445 |

## Totals bias and MAE by FORECAST weather

| bucket | games | line_bias | line_mae | ridge_fc_bias | ridge_fc_mae | ridge_v2_bias | ridge_v2_mae | ridge_wx_bias | ridge_wx_mae | ridge_wxfc_bias | ridge_wxfc_mae | xgb_v2_bias | xgb_v2_mae | xgb_wx_bias | xgb_wx_mae | xgb_wxfc_bias | xgb_wxfc_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| indoor / retractable | 544 | -2.17 | 10.92 | -1.46 | 11.08 | -1.96 | 11.09 | -1.37 | 11.00 | -1.37 | 11.00 | -2.85 | 11.11 | -2.23 | 11.06 | -2.23 | 11.06 |
| outdoor, wind < 10 | 870 | -0.13 | 10.16 | 0.50 | 10.33 | 0.01 | 10.35 | 0.14 | 10.33 | 0.36 | 10.32 | -0.05 | 10.31 | -0.17 | 10.31 | 0.28 | 10.29 |
| outdoor, wind 10-14 | 178 | 0.82 | 10.36 | 0.73 | 10.33 | 1.58 | 10.47 | 0.74 | 10.29 | 0.73 | 10.31 | 1.52 | 10.61 | 0.72 | 10.40 | 0.66 | 10.34 |
| outdoor, wind >= 15 | 83 | 2.69 | 8.92 | 2.11 | 9.83 | 4.38 | 10.12 | 3.00 | 9.82 | 1.93 | 9.73 | 4.11 | 10.16 | 2.80 | 9.75 | 2.38 | 9.92 |
| outdoor, rain/snow | 148 | 2.53 | 9.68 | 1.41 | 10.04 | 3.87 | 10.63 | 2.98 | 10.37 | 1.81 | 10.31 | 3.90 | 10.79 | 3.19 | 10.35 | 2.96 | 10.40 |
| outdoor, temp <= 32 F | 82 | -0.73 | 9.46 | 0.12 | 9.83 | 0.80 | 9.83 | 0.35 | 9.65 | 0.73 | 9.85 | 0.94 | 9.80 | 0.49 | 9.76 | 0.94 | 9.91 |

## Does the line already price the FORECAST? (outdoor test games)

Same regression as above with day-ahead forecast weather. This is the honest edge test: it uses only what was known a day before kickoff.

| outcome | n | wind | wind_10 | cold | precip |
|---|---|---|---|---|---|
| total_line (what the line does) | 1131 | -0.04 (0.05) | -0.17 (0.09) | -0.06 (0.03) | -1.31 (0.41) |
| actual total | 1131 | -0.34 (0.16) | +0.06 (0.28) | -0.05 (0.09) | -3.69 (1.20) |
| total - total_line (line's miss) | 1131 | -0.30 (0.15) | +0.22 (0.27) | +0.01 (0.09) | -2.38 (1.08) |

| wind_mph | games | mean_line | mean_total | mean_miss | under_rate |
|---|---|---|---|---|---|
| <10 | 870 | 44.85 | 44.98 | 0.13 | 0.52 |
| 10-14 | 178 | 44.14 | 43.31 | -0.82 | 0.59 |
| 15-19 | 66 | 43.19 | 40.64 | -2.55 | 0.59 |
| >=20 | 17 | 42.44 | 39.24 | -3.21 | 0.65 |
