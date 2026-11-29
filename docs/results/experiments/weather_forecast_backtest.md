# Weather backtest (exploratory)

Generated 2026-11-29 17:03 UTC by `python scripts/experiments/weather_backtest.py`. Runtime 784s. Test seasons 2019-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.

**Optimistic by construction:** the weather here is what was recorded at the game, not a forecast available at pricing time. Pre-registered settings are in the script docstring.

Coverage: {"test games": 1675, "outdoor": 1131, "outdoor with wind/temp": 1010, "outdoor with weather text": 1131, "outdoor rain/snow": 94, "outdoor wind >= 15": 123}

## Pooled, all test seasons

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_fc | 1675 | 10.171 | 13.101 | 0.282 | 10.508 | 13.313 | 1670 | 0.633 | 0.221 |
| ridge_v2 | 1675 | 10.182 | 13.117 | 0.479 | 10.590 | 13.397 | 1670 | 0.635 | 0.222 |
| ridge_wx | 1675 | 10.190 | 13.113 | 0.707 | 10.518 | 13.302 | 1670 | 0.636 | 0.222 |
| ridge_wxfc | 1675 | 10.172 | 13.102 | 0.645 | 10.512 | 13.303 | 1670 | 0.635 | 0.222 |
| xgb_v2 | 1675 | 10.213 | 13.145 | 0.677 | 10.596 | 13.421 | 1670 | 0.637 | 0.223 |
| xgb_wx | 1675 | 10.206 | 13.136 | 0.721 | 10.534 | 13.317 | 1670 | 0.637 | 0.223 |
| xgb_wxfc | 1675 | 10.208 | 13.144 | 0.689 | 10.531 | 13.315 | 1670 | 0.637 | 0.223 |

## Paired bootstrap (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_wx | ridge_v2 | abs_total | 1675 | -0.0725 | -0.1342 | -0.0118 |
| ridge_wx | ridge_v2 | abs_margin | 1675 | 0.0082 | -0.0434 | 0.0640 |
| ridge_wx | ridge_v2 | logloss_win | 1670 | 0.0008 | -0.0023 | 0.0039 |
| ridge_wxfc | ridge_v2 | abs_total | 1675 | -0.0782 | -0.1374 | -0.0177 |
| ridge_wxfc | ridge_v2 | abs_margin | 1675 | -0.0096 | -0.0549 | 0.0417 |
| ridge_wxfc | ridge_v2 | logloss_win | 1670 | 0.0000 | -0.0029 | 0.0029 |
| ridge_fc | ridge_v2 | abs_total | 1675 | -0.0819 | -0.1573 | -0.0066 |
| ridge_fc | ridge_v2 | abs_margin | 1675 | -0.0109 | -0.0546 | 0.0330 |
| ridge_fc | ridge_v2 | logloss_win | 1670 | -0.0015 | -0.0040 | 0.0011 |
| xgb_wx | xgb_v2 | abs_total | 1675 | -0.0618 | -0.1127 | -0.0075 |
| xgb_wx | xgb_v2 | abs_margin | 1675 | -0.0077 | -0.0308 | 0.0151 |
| xgb_wx | xgb_v2 | logloss_win | 1670 | -0.0003 | -0.0017 | 0.0011 |
| xgb_wxfc | xgb_v2 | abs_total | 1675 | -0.0644 | -0.1147 | -0.0165 |
| xgb_wxfc | xgb_v2 | abs_margin | 1675 | -0.0050 | -0.0259 | 0.0160 |
| xgb_wxfc | xgb_v2 | logloss_win | 1670 | 0.0002 | -0.0010 | 0.0015 |
| ridge_wxfc | ridge_wx | abs_total | 1675 | -0.0057 | -0.0528 | 0.0390 |
| ridge_wxfc | ridge_wx | abs_margin | 1675 | -0.0178 | -0.0409 | 0.0052 |
| ridge_wxfc | ridge_wx | logloss_win | 1670 | -0.0008 | -0.0022 | 0.0004 |
| ridge_wx | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.2580 | -0.6889 | 0.1858 |
| ridge_wxfc | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.2482 | -0.5828 | 0.0701 |
| ridge_fc | ridge_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.3437 | -0.7504 | 0.0524 |
| xgb_wx | xgb_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.1427 | -0.5353 | 0.2379 |
| xgb_wxfc | xgb_v2 | abs_total (outdoor, wind >= 15 only) | 123 | -0.0935 | -0.3823 | 0.1949 |
| ridge_wxfc | ridge_wx | abs_total (outdoor, wind >= 15 only) | 123 | 0.0098 | -0.3356 | 0.3526 |

## Totals bias and MAE by recorded weather (bias = mean of prediction - actual)

| bucket | games | line_bias | line_mae | ridge_fc_bias | ridge_fc_mae | ridge_v2_bias | ridge_v2_mae | ridge_wx_bias | ridge_wx_mae | ridge_wxfc_bias | ridge_wxfc_mae | xgb_v2_bias | xgb_v2_mae | xgb_wx_bias | xgb_wx_mae | xgb_wxfc_bias | xgb_wxfc_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| indoor / retractable | 544 | -2.17 | 10.92 | -1.33 | 11.00 | -1.96 | 11.09 | -1.37 | 11.00 | -1.37 | 11.00 | -2.85 | 11.11 | -2.23 | 11.06 | -2.23 | 11.06 |
| outdoor, wind < 10 | 637 | -0.75 | 10.43 | -0.14 | 10.57 | -0.66 | 10.64 | -0.18 | 10.62 | -0.32 | 10.58 | -0.76 | 10.61 | -0.51 | 10.61 | -0.45 | 10.55 |
| outdoor, wind 10-14 | 250 | 1.46 | 9.35 | 1.69 | 9.70 | 2.10 | 9.70 | 1.54 | 9.58 | 1.78 | 9.69 | 2.08 | 9.71 | 1.30 | 9.54 | 1.74 | 9.60 |
| outdoor, wind >= 15 | 123 | 1.39 | 9.94 | 1.63 | 10.43 | 3.03 | 10.77 | 0.81 | 10.51 | 1.92 | 10.52 | 2.64 | 10.79 | 0.97 | 10.65 | 1.65 | 10.70 |
| outdoor, rain/snow | 94 | 4.15 | 9.89 | 3.92 | 10.04 | 5.84 | 10.76 | 3.82 | 10.10 | 4.68 | 10.35 | 5.97 | 10.86 | 4.65 | 10.13 | 5.25 | 10.47 |
| outdoor, temp <= 32 F | 69 | -1.09 | 8.96 | -0.29 | 9.53 | 0.67 | 9.45 | 0.03 | 9.19 | 0.44 | 9.34 | 0.84 | 9.31 | 0.26 | 9.16 | 0.66 | 9.38 |

## Totals beyond the line

Regression of (total - total_line) on (pred_total - total_line), nflverse total_line (close-like, capture time unknown). O/U hit counts games where the model differs from the line by >= 1.5 points, pushes excluded.

| model_id | n | slope | slope_se | t | ou_n_(|diff|>=1.5) | ou_hit | ou_p_vs_50% |
|---|---|---|---|---|---|---|---|
| ridge_fc | 1675 | 0.109 | 0.119 | 0.912 | 948 | 0.520 | 0.229 |
| ridge_v2 | 1675 | -0.063 | 0.121 | -0.522 | 900 | 0.493 | 0.714 |
| ridge_wx | 1675 | 0.119 | 0.121 | 0.987 | 932 | 0.520 | 0.226 |
| ridge_wxfc | 1675 | 0.110 | 0.122 | 0.902 | 952 | 0.526 | 0.112 |
| xgb_v2 | 1675 | 0.000 | 0.109 | 0.002 | 960 | 0.517 | 0.317 |
| xgb_wx | 1675 | 0.155 | 0.114 | 1.354 | 956 | 0.515 | 0.383 |
| xgb_wxfc | 1675 | 0.144 | 0.114 | 1.262 | 966 | 0.528 | 0.088 |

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

{"outdoor games with both": 1010, "corr(forecast wind, recorded wind)": 0.574, "mean recorded wind": 8.52, "mean forecast wind": 7.51, "forecast rain/snow share": 0.105, "recorded rain/snow share": 0.082, "both rain/snow": 52}

## Bootstrap on games with forecast wind >= 15 mph

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_wx | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 86 | -0.3586 | -0.7795 | 0.0655 |
| ridge_wxfc | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 86 | -0.3523 | -0.8789 | 0.1846 |
| ridge_fc | ridge_v2 | abs_total (FORECAST wind >= 15 only) | 86 | -0.3142 | -0.9519 | 0.3416 |
| xgb_wx | xgb_v2 | abs_total (FORECAST wind >= 15 only) | 86 | -0.4518 | -0.8374 | -0.0941 |
| xgb_wxfc | xgb_v2 | abs_total (FORECAST wind >= 15 only) | 86 | -0.1933 | -0.6201 | 0.2545 |
| ridge_wxfc | ridge_wx | abs_total (FORECAST wind >= 15 only) | 86 | 0.0064 | -0.3936 | 0.4173 |

## Totals bias and MAE by FORECAST weather

| bucket | games | line_bias | line_mae | ridge_fc_bias | ridge_fc_mae | ridge_v2_bias | ridge_v2_mae | ridge_wx_bias | ridge_wx_mae | ridge_wxfc_bias | ridge_wxfc_mae | xgb_v2_bias | xgb_v2_mae | xgb_wx_bias | xgb_wx_mae | xgb_wxfc_bias | xgb_wxfc_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| indoor / retractable | 544 | -2.17 | 10.92 | -1.33 | 11.00 | -1.96 | 11.09 | -1.37 | 11.00 | -1.37 | 11.00 | -2.85 | 11.11 | -2.23 | 11.06 | -2.23 | 11.06 |
| outdoor, wind < 10 | 858 | -0.03 | 10.16 | 0.66 | 10.31 | 0.09 | 10.36 | 0.22 | 10.34 | 0.49 | 10.34 | 0.03 | 10.33 | -0.08 | 10.32 | 0.38 | 10.30 |
| outdoor, wind 10-14 | 187 | 0.63 | 10.39 | 0.51 | 10.32 | 1.43 | 10.45 | 0.62 | 10.31 | 0.71 | 10.25 | 1.34 | 10.55 | 0.55 | 10.39 | 0.52 | 10.32 |
| outdoor, wind >= 15 | 86 | 1.98 | 8.89 | 0.87 | 9.75 | 3.63 | 10.06 | 2.25 | 9.70 | 1.22 | 9.71 | 3.39 | 10.11 | 2.09 | 9.65 | 1.70 | 9.91 |
| outdoor, rain/snow | 120 | 2.90 | 9.95 | 1.27 | 10.44 | 4.41 | 11.23 | 3.51 | 10.92 | 2.38 | 10.82 | 4.38 | 11.29 | 3.67 | 10.82 | 3.45 | 10.89 |
| outdoor, temp <= 32 F | 80 | -1.07 | 9.38 | -0.13 | 9.95 | 0.51 | 9.77 | 0.10 | 9.62 | 0.47 | 9.80 | 0.64 | 9.72 | 0.22 | 9.71 | 0.64 | 9.84 |

## Does the line already price the FORECAST? (outdoor test games)

Same regression as above with day-ahead forecast weather. This is the honest edge test: it uses only what was known a day before kickoff.

| outcome | n | wind | wind_10 | cold | precip |
|---|---|---|---|---|---|
| total_line (what the line does) | 1131 | -0.04 (0.05) | -0.17 (0.09) | -0.06 (0.03) | -1.56 (0.46) |
| actual total | 1131 | -0.34 (0.16) | +0.07 (0.28) | -0.05 (0.09) | -4.30 (1.35) |
| total - total_line (line's miss) | 1131 | -0.30 (0.15) | +0.24 (0.27) | +0.01 (0.09) | -2.74 (1.21) |

| wind_mph | games | mean_line | mean_total | mean_miss | under_rate |
|---|---|---|---|---|---|
| <10 | 857 | 44.89 | 44.93 | 0.04 | 0.52 |
| 10-14 | 188 | 44.01 | 43.36 | -0.64 | 0.58 |
| 15-19 | 67 | 43.18 | 41.22 | -1.96 | 0.60 |
| >=20 | 19 | 42.71 | 40.63 | -2.08 | 0.58 |
