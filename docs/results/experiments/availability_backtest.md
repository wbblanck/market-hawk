# Non-QB availability backtest (exploratory)

Generated 2026-11-29 21:25 UTC by `python scripts/experiments/availability_backtest.py`. Runtime 545s. Test seasons 2017-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read. Pre-registered settings are in `src/nfl_market/features/availability.py`.

`ridge_v3_miss` uses who actually played (a stand-in for the inactive list), which is known only about 90 minutes before kickoff, not at T. It measures what a pre-kickoff re-price could add.

Coverage: {"test games": 2209, "with inj features": 2209, "with miss features": 2208, "mean missing OL regulars (inj, per team)": 0.144, "mean missing OL regulars (miss, per team)": 0.567, "mean missing WR regulars (inj, per team)": 0.063, "mean missing WR regulars (miss, per team)": 0.19, "mean missing TE regulars (inj, per team)": 0.021, "mean missing TE regulars (miss, per team)": 0.066, "mean missing RB regulars (inj, per team)": 0.015, "mean missing RB regulars (miss, per team)": 0.045, "mean missing EDGE regulars (inj, per team)": 0.03, "mean missing EDGE regulars (miss, per team)": 0.115, "mean missing IDL regulars (inj, per team)": 0.018, "mean missing IDL regulars (miss, per team)": 0.065, "mean missing LB regulars (inj, per team)": 0.05, "mean missing LB regulars (miss, per team)": 0.187, "mean missing CB regulars (inj, per team)": 0.08, "mean missing CB regulars (miss, per team)": 0.296, "mean missing S regulars (inj, per team)": 0.06, "mean missing S regulars (miss, per team)": 0.221}

## Pooled, all test seasons

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 2209 | 10.204 | 13.188 | 0.590 | 10.655 | 13.516 | 2202 | 0.632 | 0.221 |
| ridge_v3_inj | 2209 | 10.217 | 13.204 | 0.369 | 10.738 | 13.601 | 2202 | 0.632 | 0.221 |
| ridge_v3_miss | 2209 | 10.206 | 13.169 | 0.428 | 10.693 | 13.588 | 2202 | 0.631 | 0.220 |

## Paired bootstrap vs ridge_v3 (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_v3_inj | ridge_v3 | abs_margin | 2209 | 0.0129 | -0.0404 | 0.0661 |
| ridge_v3_inj | ridge_v3 | abs_total | 2209 | 0.0830 | 0.0359 | 0.1332 |
| ridge_v3_inj | ridge_v3 | logloss_win | 2202 | -0.0002 | -0.0038 | 0.0032 |
| ridge_v3_miss | ridge_v3 | abs_margin | 2209 | 0.0012 | -0.0515 | 0.0542 |
| ridge_v3_miss | ridge_v3 | abs_total | 2209 | 0.0376 | -0.0182 | 0.0928 |
| ridge_v3_miss | ridge_v3 | logloss_win | 2202 | -0.0014 | -0.0048 | 0.0020 |

## Beyond the line (nflverse close-like line)

Regression of (result - line) on (prediction - line); bets where the model differs by >= 1.5 points, pushes excluded.

| model_id | market | n | slope | slope_se | t | bets_(|diff|>=1.5) | hit | p_vs_50% |
|---|---|---|---|---|---|---|---|---|
| ridge_v3 | margin | 2209 | 0.067 | 0.089 | 0.748 | 1254 | 0.512 | 0.413 |
| ridge_v3 | total | 2209 | 0.151 | 0.106 | 1.420 | 1235 | 0.526 | 0.069 |
| ridge_v3_inj | margin | 2209 | 0.087 | 0.082 | 1.059 | 1295 | 0.513 | 0.374 |
| ridge_v3_inj | total | 2209 | 0.055 | 0.101 | 0.549 | 1265 | 0.508 | 0.574 |
| ridge_v3_miss | margin | 2209 | 0.091 | 0.088 | 1.036 | 1280 | 0.509 | 0.557 |
| ridge_v3_miss | total | 2209 | 0.066 | 0.102 | 0.651 | 1302 | 0.512 | 0.390 |

## Learned weights (fit on all seasons through 2024; points per 1.0 of missing snap share)

Margin is home minus away, so a home-side feature should be negative and an away-side one positive.

| model | feature | margin | total |
|---|---|---|---|
| ridge_v3_inj | away_inj_cb | 1.66 | 0.96 |
| ridge_v3_inj | away_inj_edge | 1.69 | 0.46 |
| ridge_v3_inj | away_inj_idl | -1.10 | 1.87 |
| ridge_v3_inj | away_inj_lb | 2.07 | 0.32 |
| ridge_v3_inj | away_inj_ol | 0.37 | -0.34 |
| ridge_v3_inj | away_inj_ol2 | 1.66 | -0.22 |
| ridge_v3_inj | away_inj_rb | -0.87 | -0.73 |
| ridge_v3_inj | away_inj_s | -0.71 | -0.07 |
| ridge_v3_inj | away_inj_te | -0.04 | 0.16 |
| ridge_v3_inj | away_inj_wr | 1.28 | 0.53 |
| ridge_v3_inj | home_inj_cb | -1.29 | 0.13 |
| ridge_v3_inj | home_inj_edge | -5.13 | -1.04 |
| ridge_v3_inj | home_inj_idl | 1.79 | -0.19 |
| ridge_v3_inj | home_inj_lb | -1.34 | 0.39 |
| ridge_v3_inj | home_inj_ol | 0.10 | -0.07 |
| ridge_v3_inj | home_inj_ol2 | -2.17 | 0.04 |
| ridge_v3_inj | home_inj_rb | -2.26 | 1.15 |
| ridge_v3_inj | home_inj_s | 0.95 | -0.35 |
| ridge_v3_inj | home_inj_te | -2.11 | 0.93 |
| ridge_v3_inj | home_inj_wr | -1.42 | 0.58 |
| ridge_v3_miss | away_miss_cb | 0.51 | 0.16 |
| ridge_v3_miss | away_miss_edge | 0.10 | 0.39 |
| ridge_v3_miss | away_miss_idl | -0.25 | 0.58 |
| ridge_v3_miss | away_miss_lb | 0.53 | 0.59 |
| ridge_v3_miss | away_miss_ol | 0.24 | -0.06 |
| ridge_v3_miss | away_miss_ol2 | 0.53 | -0.21 |
| ridge_v3_miss | away_miss_rb | -0.20 | 0.24 |
| ridge_v3_miss | away_miss_s | 0.24 | 0.07 |
| ridge_v3_miss | away_miss_te | 0.38 | -0.62 |
| ridge_v3_miss | away_miss_wr | 0.53 | -0.01 |
| ridge_v3_miss | home_miss_cb | -0.52 | -0.22 |
| ridge_v3_miss | home_miss_edge | -0.46 | 0.01 |
| ridge_v3_miss | home_miss_idl | -0.16 | -0.09 |
| ridge_v3_miss | home_miss_lb | -0.40 | 0.31 |
| ridge_v3_miss | home_miss_ol | -0.41 | 0.05 |
| ridge_v3_miss | home_miss_ol2 | -0.49 | -0.29 |
| ridge_v3_miss | home_miss_rb | -0.79 | -0.39 |
| ridge_v3_miss | home_miss_s | -0.01 | -0.28 |
| ridge_v3_miss | home_miss_te | -0.24 | -0.74 |
| ridge_v3_miss | home_miss_wr | -0.49 | -0.10 |

## Does the nflverse line price absences? (test games, clustered bootstrap by week)

`*_diff` = home-minus-away missing regular snap share for the unit (offense: OL/WR/TE/RB; defense: EDGE/IDL/LB/CB/S); `*_sum` = both teams combined (for totals). Coefficient = points per 1.0 of missing snap share. If the line prices absences fully, the coefficient on the line's miss is ~0.

**inj**

| dependent | n | inj_off_diff | inj_def_diff | features | inj_off_sum | inj_def_sum |
|---|---|---|---|---|---|---|
| spread_line (what the close prices, home pts) | 2209 | -0.96 [-1.42, -0.52] | -0.67 [-1.07, -0.22] | inj |  |  |
| margin | 2209 | -1.21 [-2.21, -0.24] | -1.18 [-2.23, -0.05] | inj |  |  |
| margin - spread_line (close's miss) | 2209 | -0.25 [-1.13, +0.57] | -0.52 [-1.40, +0.40] | inj |  |  |
| total_line | 2209 |  |  | inj | -0.88 [-1.19, -0.56] | +0.03 [-0.28, +0.35] |
| total | 2209 |  |  | inj | -0.20 [-1.13, +0.72] | +0.53 [-0.27, +1.34] |
| total - total_line | 2209 |  |  | inj | +0.68 [-0.17, +1.53] | +0.49 [-0.31, +1.28] |

**miss**

| dependent | n | features | miss_off_diff | miss_def_diff | miss_off_sum | miss_def_sum |
|---|---|---|---|---|---|---|
| spread_line (what the close prices, home pts) | 2208 | miss | -1.03 [-1.25, -0.82] | -0.54 [-0.71, -0.38] |  |  |
| margin | 2208 | miss | -1.62 [-2.10, -1.12] | -0.99 [-1.36, -0.61] |  |  |
| margin - spread_line (close's miss) | 2208 | miss | -0.59 [-1.00, -0.18] | -0.45 [-0.83, -0.08] |  |  |
| total_line | 2208 | miss |  |  | -0.46 [-0.60, -0.32] | +0.17 [+0.04, +0.30] |
| total | 2208 | miss |  |  | -0.51 [-0.95, -0.05] | +0.16 [-0.25, +0.58] |
| total - total_line | 2208 | miss |  |  | -0.05 [-0.51, +0.41] | -0.01 [-0.40, +0.37] |

## Open to close (SBRO)

If the open is posted before injury news, the line should move toward the healthier team. A non-zero coefficient on 'vs open' with ~0 on 'vs close' means the market catches up by the close: an edge exists only if we price the news before the line moves.

1339 games 2017-2021 with SBRO open and close.

**inj**

| dependent | n | inj_off_diff | inj_def_diff | features | inj_off_sum | inj_def_sum |
|---|---|---|---|---|---|---|
| spread move toward home (close - open) | 1339 | -0.56 [-0.86, -0.27] | -0.34 [-0.51, -0.15] | inj |  |  |
| margin vs open line | 1339 | -0.89 [-2.02, +0.27] | -0.94 [-2.35, +0.59] | inj |  |  |
| margin vs close line | 1339 | -0.33 [-1.47, +0.77] | -0.61 [-1.97, +0.88] | inj |  |  |
| total move (close - open) | 1339 |  |  | inj | -0.33 [-0.54, -0.12] | +0.27 [+0.06, +0.47] |
| total vs open | 1339 |  |  | inj | +0.28 [-0.93, +1.50] | +0.49 [-0.73, +1.66] |
| total vs close | 1339 |  |  | inj | +0.61 [-0.61, +1.83] | +0.23 [-0.94, +1.36] |

**miss**

| dependent | n | features | miss_off_diff | miss_def_diff | miss_off_sum | miss_def_sum |
|---|---|---|---|---|---|---|
| spread move toward home (close - open) | 1338 | miss | -0.38 [-0.52, -0.25] | -0.27 [-0.38, -0.15] |  |  |
| margin vs open line | 1338 | miss | -0.95 [-1.49, -0.45] | -0.67 [-1.13, -0.21] |  |  |
| margin vs close line | 1338 | miss | -0.57 [-1.11, -0.09] | -0.41 [-0.87, +0.04] |  |  |
| total move (close - open) | 1338 | miss |  |  | -0.15 [-0.22, -0.08] | +0.11 [+0.05, +0.18] |
| total vs open | 1338 | miss |  |  | -0.15 [-0.70, +0.37] | +0.17 [-0.30, +0.62] |
| total vs close | 1338 | miss |  |  | -0.00 [-0.57, +0.51] | +0.06 [-0.40, +0.48] |


## By season

| model_id | season | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 2017 | 267 | 10.514 | 13.737 | 0.111 | 11.278 | 14.318 | 267 | 0.620 | 0.216 |
| ridge_v3 | 2018 | 267 | 9.985 | 13.094 | 0.336 | 10.898 | 14.016 | 265 | 0.620 | 0.216 |
| ridge_v3 | 2019 | 267 | 10.501 | 13.399 | 2.511 | 10.879 | 13.614 | 266 | 0.640 | 0.224 |
| ridge_v3 | 2020 | 269 | 10.039 | 12.956 | 1.826 | 10.484 | 13.392 | 268 | 0.625 | 0.217 |
| ridge_v3 | 2021 | 285 | 11.104 | 14.022 | -0.085 | 10.935 | 13.448 | 284 | 0.650 | 0.229 |
| ridge_v3 | 2022 | 284 | 8.966 | 11.707 | 0.606 | 10.556 | 13.362 | 282 | 0.633 | 0.221 |
| ridge_v3 | 2023 | 285 | 10.429 | 13.538 | -0.522 | 10.332 | 13.174 | 285 | 0.650 | 0.229 |
| ridge_v3 | 2024 | 285 | 10.109 | 12.943 | 0.080 | 9.940 | 12.833 | 285 | 0.616 | 0.213 |
| ridge_v3_inj | 2017 | 267 | 10.635 | 13.731 | 0.081 | 11.380 | 14.410 | 267 | 0.622 | 0.217 |
| ridge_v3_inj | 2018 | 267 | 10.021 | 13.197 | 0.530 | 11.038 | 14.255 | 265 | 0.624 | 0.217 |
| ridge_v3_inj | 2019 | 267 | 10.533 | 13.482 | 2.318 | 11.045 | 13.850 | 266 | 0.640 | 0.224 |
| ridge_v3_inj | 2020 | 269 | 10.027 | 12.922 | 1.532 | 10.666 | 13.480 | 268 | 0.623 | 0.216 |
| ridge_v3_inj | 2021 | 285 | 11.119 | 14.007 | -0.422 | 10.995 | 13.517 | 284 | 0.649 | 0.228 |
| ridge_v3_inj | 2022 | 284 | 8.960 | 11.741 | 0.214 | 10.606 | 13.359 | 282 | 0.634 | 0.221 |
| ridge_v3_inj | 2023 | 285 | 10.384 | 13.556 | -0.886 | 10.402 | 13.220 | 285 | 0.647 | 0.228 |
| ridge_v3_inj | 2024 | 285 | 10.078 | 12.896 | -0.237 | 9.848 | 12.744 | 285 | 0.615 | 0.213 |
| ridge_v3_miss | 2017 | 267 | 10.585 | 13.790 | 0.345 | 11.290 | 14.295 | 267 | 0.622 | 0.217 |
| ridge_v3_miss | 2018 | 267 | 10.068 | 13.162 | 0.531 | 11.043 | 14.317 | 265 | 0.626 | 0.218 |
| ridge_v3_miss | 2019 | 267 | 10.500 | 13.422 | 2.274 | 10.909 | 13.675 | 266 | 0.636 | 0.223 |
| ridge_v3_miss | 2020 | 269 | 9.995 | 12.876 | 1.549 | 10.607 | 13.461 | 268 | 0.619 | 0.214 |
| ridge_v3_miss | 2021 | 285 | 11.072 | 13.945 | -0.380 | 10.934 | 13.486 | 284 | 0.648 | 0.228 |
| ridge_v3_miss | 2022 | 284 | 8.921 | 11.683 | 0.225 | 10.542 | 13.488 | 282 | 0.629 | 0.219 |
| ridge_v3_miss | 2023 | 285 | 10.323 | 13.508 | -0.904 | 10.337 | 13.177 | 285 | 0.644 | 0.227 |
| ridge_v3_miss | 2024 | 285 | 10.199 | 12.865 | -0.038 | 9.949 | 12.826 | 285 | 0.620 | 0.216 |
