# Special teams, explosive plays, third downs and points per drive: backtest (exploratory)

Generated 2026-11-29 17:18 UTC by `python scripts/experiments/drives_backtest.py`. Runtime 1745s. Test seasons 2015-2024 on the step-3 fold table (training on every earlier season from 1999, weekly rolling origin, T = kickoff - 24h). Stacks are scored 2018-2024 (they need 3 earlier OOF seasons). 2025 (holdout) and 2026 were not read.

Settings were fixed before the first scored run (script and `nfl_market.features.drives` docstrings). Exploratory: not preregistered in the experiment log, no leakage audit sign-off.

## Pooled, 2015-2024

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| elo_v1 | 2743 | 10.176 | 13.145 | -0.465 | 10.982 | 13.881 | 2734 | 0.635 | 0.222 |
| kalman_gs_v1 | 2743 | 10.152 | 13.091 | -0.345 |  |  | 2734 | 0.636 | 0.222 |
| ridge_v2 | 2743 | 10.110 | 13.052 | 0.306 | 10.678 | 13.560 | 2734 | 0.631 | 0.221 |
| ridge_v2_dr | 2743 | 10.109 | 13.041 | 0.159 | 10.693 | 13.533 | 2734 | 0.632 | 0.221 |
| ridge_v2_sd | 2743 | 10.105 | 13.036 | 0.161 | 10.693 | 13.529 | 2734 | 0.631 | 0.220 |
| ridge_v2_st | 2743 | 10.108 | 13.047 | 0.302 | 10.692 | 13.558 | 2734 | 0.631 | 0.221 |
| stack_v2 | 1942 | 10.166 | 13.116 | 0.354 | 10.635 | 13.514 | 1935 | 0.634 | 0.222 |
| stack_v2_sd | 1942 | 10.148 | 13.093 | 0.206 | 10.639 | 13.473 | 1935 | 0.633 | 0.221 |
| xgb_v2 | 2743 | 10.142 | 13.069 | 0.530 | 10.661 | 13.564 | 2734 | 0.633 | 0.222 |
| xgb_v2_sd | 2743 | 10.155 | 13.064 | 0.434 | 10.667 | 13.530 | 2734 | 0.633 | 0.222 |

## By half

| seasons | model_id | n_games | mae_margin | mae_total | logloss_win |
|---|---|---|---|---|---|
| 2015-2019 | elo_v1 | 1335 | 10.174 | 11.102 | 0.633 |
| 2015-2019 | kalman_gs_v1 | 1335 | 10.117 |  | 0.632 |
| 2015-2019 | ridge_v2 | 1335 | 10.106 | 10.841 | 0.629 |
| 2015-2019 | ridge_v2_dr | 1335 | 10.108 | 10.831 | 0.629 |
| 2015-2019 | ridge_v2_sd | 1335 | 10.103 | 10.830 | 0.629 |
| 2015-2019 | ridge_v2_st | 1335 | 10.104 | 10.867 | 0.628 |
| 2015-2019 | stack_v2 | 534 | 10.286 | 10.962 | 0.630 |
| 2015-2019 | stack_v2_sd | 534 | 10.246 | 10.881 | 0.629 |
| 2015-2019 | xgb_v2 | 1335 | 10.142 | 10.791 | 0.629 |
| 2015-2019 | xgb_v2_sd | 1335 | 10.164 | 10.770 | 0.630 |
| 2020-2024 | elo_v1 | 1408 | 10.179 | 10.869 | 0.637 |
| 2020-2024 | kalman_gs_v1 | 1408 | 10.185 |  | 0.640 |
| 2020-2024 | ridge_v2 | 1408 | 10.115 | 10.524 | 0.634 |
| 2020-2024 | ridge_v2_dr | 1408 | 10.110 | 10.563 | 0.634 |
| 2020-2024 | ridge_v2_sd | 1408 | 10.107 | 10.564 | 0.634 |
| 2020-2024 | ridge_v2_st | 1408 | 10.113 | 10.526 | 0.634 |
| 2020-2024 | stack_v2 | 1408 | 10.120 | 10.511 | 0.635 |
| 2020-2024 | stack_v2_sd | 1408 | 10.111 | 10.548 | 0.635 |
| 2020-2024 | xgb_v2 | 1408 | 10.142 | 10.537 | 0.637 |
| 2020-2024 | xgb_v2_sd | 1408 | 10.146 | 10.568 | 0.637 |

## Paired bootstrap (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_v2_st | ridge_v2 | abs_margin | 2743 | -0.0021 | -0.0094 | 0.0054 |
| ridge_v2_st | ridge_v2 | abs_total | 2743 | 0.0138 | -0.0090 | 0.0364 |
| ridge_v2_st | ridge_v2 | logloss_win | 2734 | -0.0001 | -0.0005 | 0.0003 |
| ridge_v2_st | ridge_v2 | abs_margin [2015-2019] | 1335 | -0.0020 | -0.0121 | 0.0080 |
| ridge_v2_st | ridge_v2 | abs_total [2015-2019] | 1335 | 0.0260 | -0.0195 | 0.0740 |
| ridge_v2_st | ridge_v2 | abs_margin [2020-2024] | 1408 | -0.0022 | -0.0131 | 0.0080 |
| ridge_v2_st | ridge_v2 | abs_total [2020-2024] | 1408 | 0.0023 | -0.0056 | 0.0102 |
| ridge_v2_dr | ridge_v2 | abs_margin | 2743 | -0.0018 | -0.0375 | 0.0339 |
| ridge_v2_dr | ridge_v2 | abs_total | 2743 | 0.0156 | -0.0291 | 0.0619 |
| ridge_v2_dr | ridge_v2 | logloss_win | 2734 | 0.0002 | -0.0018 | 0.0023 |
| ridge_v2_dr | ridge_v2 | abs_margin [2015-2019] | 1335 | 0.0019 | -0.0602 | 0.0591 |
| ridge_v2_dr | ridge_v2 | abs_total [2015-2019] | 1335 | -0.0094 | -0.0848 | 0.0638 |
| ridge_v2_dr | ridge_v2 | abs_margin [2020-2024] | 1408 | -0.0053 | -0.0437 | 0.0346 |
| ridge_v2_dr | ridge_v2 | abs_total [2020-2024] | 1408 | 0.0392 | -0.0204 | 0.0964 |
| ridge_v2_sd | ridge_v2 | abs_margin | 2743 | -0.0051 | -0.0412 | 0.0313 |
| ridge_v2_sd | ridge_v2 | abs_total | 2743 | 0.0155 | -0.0306 | 0.0639 |
| ridge_v2_sd | ridge_v2 | logloss_win | 2734 | -0.0000 | -0.0020 | 0.0021 |
| ridge_v2_sd | ridge_v2 | abs_margin [2015-2019] | 1335 | -0.0023 | -0.0644 | 0.0549 |
| ridge_v2_sd | ridge_v2 | abs_total [2015-2019] | 1335 | -0.0107 | -0.0886 | 0.0651 |
| ridge_v2_sd | ridge_v2 | abs_margin [2020-2024] | 1408 | -0.0077 | -0.0476 | 0.0315 |
| ridge_v2_sd | ridge_v2 | abs_total [2020-2024] | 1408 | 0.0403 | -0.0193 | 0.0974 |
| xgb_v2_sd | xgb_v2 | abs_margin | 2743 | 0.0125 | -0.0129 | 0.0385 |
| xgb_v2_sd | xgb_v2 | abs_total | 2743 | 0.0058 | -0.0377 | 0.0481 |
| xgb_v2_sd | xgb_v2 | logloss_win | 2734 | 0.0002 | -0.0012 | 0.0016 |
| xgb_v2_sd | xgb_v2 | abs_margin [2015-2019] | 1335 | 0.0214 | -0.0146 | 0.0585 |
| xgb_v2_sd | xgb_v2 | abs_total [2015-2019] | 1335 | -0.0210 | -0.0786 | 0.0361 |
| xgb_v2_sd | xgb_v2 | abs_margin [2020-2024] | 1408 | 0.0041 | -0.0298 | 0.0383 |
| xgb_v2_sd | xgb_v2 | abs_total [2020-2024] | 1408 | 0.0312 | -0.0297 | 0.0939 |
| stack_v2_sd | stack_v2 | abs_margin | 1942 | -0.0177 | -0.0401 | 0.0043 |
| stack_v2_sd | stack_v2 | abs_total | 1942 | 0.0042 | -0.0393 | 0.0485 |
| stack_v2_sd | stack_v2 | logloss_win | 1935 | -0.0008 | -0.0021 | 0.0006 |
| stack_v2_sd | stack_v2 | abs_margin [2015-2019] | 534 | -0.0402 | -0.0938 | 0.0171 |
| stack_v2_sd | stack_v2 | abs_total [2015-2019] | 534 | -0.0811 | -0.1719 | 0.0047 |
| stack_v2_sd | stack_v2 | abs_margin [2020-2024] | 1408 | -0.0092 | -0.0317 | 0.0136 |
| stack_v2_sd | stack_v2 | abs_total [2020-2024] | 1408 | 0.0365 | -0.0169 | 0.0897 |

## Beyond the line: spreads

Regression of (result - line) on (prediction - line), nflverse spread_line. Hit = ATS hit rate where the model differs from the line by at least 1.5 points, pushes excluded.

| model_id | n | slope | se | t | hit_n_(|diff|>=1.5) | hit | p_vs_50% |
|---|---|---|---|---|---|---|---|
| elo_v1 | 2743 | 0.060 | 0.074 | 0.802 | 1682 | 0.513 | 0.294 |
| kalman_gs_v1 | 2743 | 0.060 | 0.079 | 0.754 | 1599 | 0.508 | 0.516 |
| ridge_v2 | 2743 | 0.099 | 0.081 | 1.224 | 1530 | 0.519 | 0.145 |
| ridge_v2_dr | 2743 | 0.100 | 0.082 | 1.218 | 1525 | 0.511 | 0.384 |
| ridge_v2_sd | 2743 | 0.108 | 0.082 | 1.327 | 1537 | 0.508 | 0.540 |
| ridge_v2_st | 2743 | 0.107 | 0.080 | 1.332 | 1550 | 0.515 | 0.233 |
| stack_v2 | 1942 | 0.081 | 0.098 | 0.832 | 1071 | 0.500 | 1.000 |
| stack_v2_sd | 1942 | 0.108 | 0.098 | 1.105 | 1067 | 0.501 | 0.951 |
| xgb_v2 | 2743 | 0.104 | 0.081 | 1.287 | 1538 | 0.495 | 0.702 |
| xgb_v2_sd | 2743 | 0.103 | 0.081 | 1.276 | 1540 | 0.502 | 0.899 |

## Beyond the line: totals

| model_id | n | slope | se | t | hit_n_(|diff|>=1.5) | hit | p_vs_50% |
|---|---|---|---|---|---|---|---|
| elo_v1 | 2743 | -0.017 | 0.063 | -0.264 | 1991 | 0.494 | 0.591 |
| ridge_v2 | 2743 | -0.117 | 0.096 | -1.215 | 1503 | 0.493 | 0.606 |
| ridge_v2_dr | 2743 | -0.093 | 0.095 | -0.983 | 1517 | 0.502 | 0.918 |
| ridge_v2_sd | 2743 | -0.089 | 0.095 | -0.933 | 1524 | 0.499 | 0.939 |
| ridge_v2_st | 2743 | -0.101 | 0.095 | -1.057 | 1528 | 0.491 | 0.522 |
| stack_v2 | 1942 | -0.070 | 0.111 | -0.631 | 1101 | 0.503 | 0.857 |
| stack_v2_sd | 1942 | -0.057 | 0.114 | -0.499 | 1100 | 0.509 | 0.567 |
| xgb_v2 | 2743 | -0.043 | 0.089 | -0.481 | 1599 | 0.508 | 0.548 |
| xgb_v2_sd | 2743 | -0.015 | 0.090 | -0.168 | 1579 | 0.501 | 0.960 |

## Does the line already price these features?

One feature at a time, standardised (1 sd). Margin rows use home minus away (offence plus opponent defence allowed); total rows use the sum over both offences. `result_coef` = points the feature moves the result, `line_coef` = points it moves the line, `result - line_coef` = what is left after the line.

| target | feature (per 1 sd) | n | result_coef | result_t | line_coef | line_t | result - line_coef | result - line_t |
|---|---|---|---|---|---|---|---|---|
| margin | st_net | 2743 | 1.412 | 5.182 | 0.777 | 6.941 | 0.635 | 2.591 |
| margin | expl | 2743 | 3.667 | 14.072 | 3.510 | 38.605 | 0.157 | 0.647 |
| margin | 3d | 2743 | 3.811 | 14.765 | 3.684 | 41.937 | 0.127 | 0.519 |
| margin | ppd | 2743 | 5.315 | 20.704 | 4.977 | 74.148 | 0.338 | 1.371 |
| total | st_net | 2743 | 0.166 | 0.605 | 0.256 | 3.058 | -0.090 | -0.346 |
| total | expl | 2743 | 2.256 | 8.194 | 2.112 | 29.873 | 0.144 | 0.549 |
| total | 3d | 2743 | 2.118 | 8.217 | 2.355 | 34.832 | -0.237 | -0.942 |
| total | ppd | 2743 | 2.679 | 9.891 | 3.041 | 50.547 | -0.362 | -1.388 |

Joint regression of (result - line) on all four (per 1 sd):

| target | feature (per 1 sd) | coef_points | se | t |
|---|---|---|---|---|
| margin - line | st_net | 0.582 | 0.260 | 2.235 |
| margin - line | expl | 0.017 | 0.316 | 0.054 |
| margin - line | 3d | -0.077 | 0.349 | -0.220 |
| margin - line | ppd | 0.261 | 0.428 | 0.609 |
| total - line | st_net | -0.073 | 0.261 | -0.279 |
| total - line | expl | 0.464 | 0.301 | 1.541 |
| total - line | 3d | 0.178 | 0.396 | 0.449 |
| total - line | ppd | -0.728 | 0.449 | -1.622 |

## Post-hoc check: special teams against the spread

Added after reading the results above (not fixed in advance; the main run had eight line tests, so a single
|t| = 2.6 is borderline once that is allowed for). Margin minus spread line on the home-minus-away net
special-teams EWMA, per 1 sd (1.6 EPA per game), by season; then ATS cover rate of the side with the better
special-teams form by quintile of the edge (pushes excluded).

| seasons | n | coef_per_sd | se | t |
|---|---|---|---|---|
| 2015-2019 | 1335 | 0.512 | 0.345 | 1.487 |
| 2020-2024 | 1408 | 0.778 | 0.347 | 2.242 |
| 2015 | 267 | 0.366 | 0.843 | 0.435 |
| 2016 | 267 | 1.003 | 0.724 | 1.386 |
| 2017 | 267 | 0.438 | 0.649 | 0.675 |
| 2018 | 267 | 0.311 | 0.745 | 0.417 |
| 2019 | 267 | 0.293 | 1.042 | 0.281 |
| 2020 | 269 | 0.191 | 0.714 | 0.267 |
| 2021 | 285 | 1.404 | 0.752 | 1.867 |
| 2022 | 284 | 0.816 | 0.608 | 1.342 |
| 2023 | 285 | 1.052 | 0.971 | 1.083 |
| 2024 | 285 | 0.346 | 0.886 | 0.390 |

| st_net quintile | mean edge (EPA/g) | n | side with better ST covers | p |
|---|---|---|---|---|
| 1 | -2.325 | 533 | 0.542 | 0.057 |
| 2 | -0.867 | 529 | 0.505 | 0.862 |
| 3 | 0.015 | 541 | 0.556 | 0.010 |
| 4 | 0.856 | 533 | 0.501 | 1.000 |
| 5 | 2.335 | 533 | 0.492 | 0.729 |

## Feature coverage on test games

| feature | non_missing | mean | sd |
|---|---|---|---|
| home_st_net_ewm | 1.0000 | 0.0014 | 1.1464 |
| away_st_net_ewm | 1.0000 | -0.0030 | 1.1407 |
| home_off_expl_ewm | 1.0000 | 0.0885 | 0.0129 |
| home_def_expl_ewm | 1.0000 | 0.0886 | 0.0118 |
| home_off_3d_ewm | 1.0000 | 0.3901 | 0.0457 |
| home_def_3d_ewm | 1.0000 | 0.3907 | 0.0391 |
| home_off_ppd_ewm | 1.0000 | 1.9648 | 0.3772 |
| home_def_ppd_ewm | 1.0000 | 1.9667 | 0.2848 |
| away_off_expl_ewm | 1.0000 | 0.0884 | 0.0128 |
| away_def_expl_ewm | 1.0000 | 0.0884 | 0.0116 |
| away_off_3d_ewm | 1.0000 | 0.3901 | 0.0450 |
| away_def_3d_ewm | 1.0000 | 0.3895 | 0.0388 |
| away_off_ppd_ewm | 1.0000 | 1.9644 | 0.3685 |
| away_def_ppd_ewm | 1.0000 | 1.9618 | 0.2837 |

Fit+predict seconds: {"elo_v1": 13.8, "kalman_gs_v1": 13.9, "ridge_v2": 239.8, "xgb_v2": 282.3, "ridge_v2_st": 272.6, "ridge_v2_dr": 279.0, "ridge_v2_sd": 277.0, "xgb_v2_sd": 347.6}

## Conclusions

1. No accuracy gain. Adding any of the four feature groups to ridge_v2, xgb_v2 or the stack does not make
   margins, totals or win probabilities more accurate on 2015-2024. Every paired-bootstrap interval includes
   zero; the largest point changes are -0.018 margin MAE (stack_v2_sd) and +0.016 totals MAE (worse, Ridge).
   Both halves agree.
2. Explosive plays, third-down rate and points per drive are already in the line. Each moves the result by
   about 2-5 points per sd and moves the nflverse line by almost exactly the same amount; what is left over
   (result minus line) is under 0.4 points per sd with |t| <= 1.4 for spreads and totals.
3. Special teams is the one thing the line seems to under-price, and only slightly. Net special-teams form
   moves the margin by 1.4 points per sd but the line by only 0.8, leaving 0.6 points per sd (t = 2.6, 2.2 when
   the other three are held fixed). The sign is positive in all ten seasons, but no single season is
   significant, the post-hoc ATS check is mixed (the better special-teams side covers 54.2% in the bottom
   quintile, 49.2% in the top), and the model built with it (ridge_v2_st) is not more accurate. Too small and
   too uncertain to bet on.
4. Beyond-the-line slopes stay non-significant for every model (largest |t| = 1.33); ATS / over-under hit
   rates are 49.1%-51.9%.

Caveats: the nflverse line's capture time is unknown (close-like). 2025 was not used, so the special-teams
lead can only be checked out of sample on 2026 games against our own captured lines. Field-goal accuracy is
mostly kicker luck, so a kicker-aware or longer-memory special-teams feature might do better; it was not tried.

Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0.
