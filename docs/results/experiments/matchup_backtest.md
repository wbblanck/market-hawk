# Coverage and run-direction matchup features backtest (exploratory)

Generated 2026-11-29 10:39 UTC by `python scripts/experiments/matchup_backtest.py`. Report rebuilt from the saved predictions (`--from-saved`); the model run took about 20 minutes. Scored test seasons 2019-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.

Settings were fixed before the first scored run (script and `nfl_market.features.matchup` docstrings). Exploratory: not preregistered in the experiment log, no leakage audit sign-off.

## Pooled, 2019-2024

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| elo_v1 | 1675 | 10.215 | 13.198 | -0.098 | 10.924 | 13.749 | 1670 | 0.637 | 0.223 |
| kalman_gs_v1 | 1675 | 10.215 | 13.143 | 0.004 |  |  | 1670 | 0.639 | 0.224 |
| ridge_v2 | 1675 | 10.182 | 13.117 | 0.479 | 10.590 | 13.397 | 1670 | 0.635 | 0.222 |
| ridge_v2_mm | 1675 | 10.173 | 13.105 | -0.112 | 10.641 | 13.424 | 1670 | 0.634 | 0.221 |
| ridge_v2_mmt | 1675 | 10.184 | 13.123 | -0.140 | 10.661 | 13.453 | 1670 | 0.636 | 0.222 |
| stack_v2 | 1675 | 10.181 | 13.111 | 0.384 | 10.573 | 13.386 | 1670 | 0.635 | 0.222 |
| stack_v2_mm | 1675 | 10.190 | 13.121 | -0.024 | 10.613 | 13.404 | 1670 | 0.636 | 0.222 |
| xgb_v2 | 1675 | 10.213 | 13.145 | 0.677 | 10.596 | 13.421 | 1670 | 0.637 | 0.223 |
| xgb_v2_mmc | 1675 | 10.238 | 13.189 | -0.002 | 10.623 | 13.422 | 1670 | 0.637 | 0.223 |

## By charting source

| era | model_id | n_games | mae_margin | mae_total | logloss_win |
|---|---|---|---|---|---|
| NGS tags 2019-2022 | elo_v1 | 1105 | 10.155 | 11.180 | 0.637 |
| NGS tags 2019-2022 | kalman_gs_v1 | 1105 | 10.148 |  | 0.640 |
| NGS tags 2019-2022 | ridge_v2 | 1105 | 10.141 | 10.819 | 0.636 |
| NGS tags 2019-2022 | ridge_v2_mm | 1105 | 10.122 | 10.882 | 0.634 |
| NGS tags 2019-2022 | ridge_v2_mmt | 1105 | 10.121 | 10.907 | 0.637 |
| NGS tags 2019-2022 | stack_v2 | 1105 | 10.136 | 10.789 | 0.636 |
| NGS tags 2019-2022 | stack_v2_mm | 1105 | 10.134 | 10.839 | 0.636 |
| NGS tags 2019-2022 | xgb_v2 | 1105 | 10.185 | 10.801 | 0.638 |
| NGS tags 2019-2022 | xgb_v2_mmc | 1105 | 10.200 | 10.845 | 0.637 |
| FTN tags 2023-2024 | elo_v1 | 570 | 10.331 | 10.428 | 0.636 |
| FTN tags 2023-2024 | kalman_gs_v1 | 570 | 10.345 |  | 0.638 |
| FTN tags 2023-2024 | ridge_v2 | 570 | 10.261 | 10.145 | 0.633 |
| FTN tags 2023-2024 | ridge_v2_mm | 570 | 10.272 | 10.174 | 0.633 |
| FTN tags 2023-2024 | ridge_v2_mmt | 570 | 10.306 | 10.184 | 0.635 |
| FTN tags 2023-2024 | stack_v2 | 570 | 10.269 | 10.153 | 0.634 |
| FTN tags 2023-2024 | stack_v2_mm | 570 | 10.297 | 10.174 | 0.635 |
| FTN tags 2023-2024 | xgb_v2 | 570 | 10.269 | 10.198 | 0.636 |
| FTN tags 2023-2024 | xgb_v2_mmc | 570 | 10.312 | 10.194 | 0.638 |

## Paired bootstrap (candidate minus baseline; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_v2_mm | ridge_v2 | abs_margin | 1675 | -0.0086 | -0.0614 | 0.0445 |
| ridge_v2_mm | ridge_v2 | abs_total | 1675 | 0.0514 | 0.0085 | 0.0916 |
| ridge_v2_mm | ridge_v2 | logloss_win | 1670 | -0.0011 | -0.0040 | 0.0019 |
| ridge_v2_mm | ridge_v2 | abs_margin [NGS tags 2019-2022] | 1105 | -0.0190 | -0.0937 | 0.0563 |
| ridge_v2_mm | ridge_v2 | abs_margin [FTN tags 2023-2024] | 570 | 0.0116 | -0.0415 | 0.0656 |
| ridge_v2_mmt | ridge_v2 | abs_margin | 1675 | 0.0018 | -0.0584 | 0.0645 |
| ridge_v2_mmt | ridge_v2 | abs_total | 1675 | 0.0713 | 0.0223 | 0.1175 |
| ridge_v2_mmt | ridge_v2 | logloss_win | 1670 | 0.0010 | -0.0027 | 0.0046 |
| ridge_v2_mmt | ridge_v2 | abs_margin [NGS tags 2019-2022] | 1105 | -0.0205 | -0.1080 | 0.0679 |
| ridge_v2_mmt | ridge_v2 | abs_margin [FTN tags 2023-2024] | 570 | 0.0449 | -0.0182 | 0.1119 |
| xgb_v2_mmc | xgb_v2 | abs_margin | 1675 | 0.0249 | -0.0306 | 0.0772 |
| xgb_v2_mmc | xgb_v2 | abs_total | 1675 | 0.0276 | -0.0195 | 0.0718 |
| xgb_v2_mmc | xgb_v2 | logloss_win | 1670 | 0.0004 | -0.0027 | 0.0036 |
| xgb_v2_mmc | xgb_v2 | abs_margin [NGS tags 2019-2022] | 1105 | 0.0156 | -0.0545 | 0.0847 |
| xgb_v2_mmc | xgb_v2 | abs_margin [FTN tags 2023-2024] | 570 | 0.0431 | -0.0282 | 0.1183 |
| stack_v2_mm | stack_v2 | abs_margin | 1675 | 0.0082 | -0.0222 | 0.0394 |
| stack_v2_mm | stack_v2 | abs_total | 1675 | 0.0397 | -0.0033 | 0.0810 |
| stack_v2_mm | stack_v2 | logloss_win | 1670 | 0.0002 | -0.0017 | 0.0019 |
| stack_v2_mm | stack_v2 | abs_margin [NGS tags 2019-2022] | 1105 | -0.0020 | -0.0425 | 0.0409 |
| stack_v2_mm | stack_v2 | abs_margin [FTN tags 2023-2024] | 570 | 0.0282 | -0.0107 | 0.0679 |

## Beyond the line: spreads

Regression of (result - line) on (prediction - line), nflverse spread_line. Hit = ATS hit rate where the model differs from the line by at least 1.5 points, pushes excluded.

| model_id | n | slope | se | t | hit_n_(|diff|>=1.5) | hit | p_vs_50% |
|---|---|---|---|---|---|---|---|
| elo_v1 | 1675 | 0.025 | 0.094 | 0.262 | 1019 | 0.502 | 0.900 |
| kalman_gs_v1 | 1675 | 0.059 | 0.096 | 0.616 | 1008 | 0.510 | 0.550 |
| ridge_v2 | 1675 | 0.069 | 0.101 | 0.689 | 951 | 0.509 | 0.604 |
| ridge_v2_mm | 1675 | 0.089 | 0.100 | 0.889 | 980 | 0.503 | 0.873 |
| ridge_v2_mmt | 1675 | 0.078 | 0.097 | 0.799 | 995 | 0.508 | 0.657 |
| stack_v2 | 1675 | 0.057 | 0.103 | 0.555 | 920 | 0.496 | 0.817 |
| stack_v2_mm | 1675 | 0.047 | 0.102 | 0.466 | 946 | 0.505 | 0.770 |
| xgb_v2 | 1675 | 0.073 | 0.101 | 0.721 | 968 | 0.488 | 0.460 |
| xgb_v2_mmc | 1675 | 0.010 | 0.100 | 0.102 | 993 | 0.487 | 0.446 |

## Beyond the line: totals

| model_id | n | slope | se | t | hit_n_(|diff|>=1.5) | hit | p_vs_50% |
|---|---|---|---|---|---|---|---|
| elo_v1 | 1675 | -0.007 | 0.076 | -0.095 | 1220 | 0.495 | 0.753 |
| ridge_v2 | 1675 | -0.063 | 0.121 | -0.522 | 900 | 0.493 | 0.714 |
| ridge_v2_mm | 1675 | -0.096 | 0.120 | -0.801 | 959 | 0.491 | 0.605 |
| ridge_v2_mmt | 1675 | -0.121 | 0.117 | -1.032 | 969 | 0.483 | 0.304 |
| stack_v2 | 1675 | -0.029 | 0.119 | -0.247 | 924 | 0.496 | 0.818 |
| stack_v2_mm | 1675 | -0.016 | 0.112 | -0.140 | 973 | 0.504 | 0.847 |
| xgb_v2 | 1675 | 0.000 | 0.109 | 0.002 | 960 | 0.517 | 0.317 |
| xgb_v2_mmc | 1675 | -0.002 | 0.107 | -0.021 | 992 | 0.510 | 0.546 |

## Direct test: do matchup edges predict result minus line?

Margin rows use home minus away; total rows use home plus away. Coefficients in points per 1 sd.

| target | feature (per 1 sd) | n | coef_points | se | t |
|---|---|---|---|---|---|
| margin - line | cov_mm | 1675 | -0.035 | 0.329 | -0.107 |
| margin - line | mofo_mm | 1675 | 0.302 | 0.336 | 0.897 |
| margin - line | run_mm | 1675 | 0.134 | 0.306 | 0.437 |
| total - line | cov_mm | 1675 | -0.551 | 0.339 | -1.625 |
| total - line | mofo_mm | 1675 | -0.022 | 0.319 | -0.069 |
| total - line | run_mm | 1675 | -0.022 | 0.311 | -0.072 |

## Feature coverage on scored games

| feature | non_missing | sd |
|---|---|---|
| home_cov_mm | 1.0000 | 0.0060 |
| home_mofo_mm | 1.0000 | 0.0054 |
| home_run_mm | 1.0000 | 0.0026 |
| away_cov_mm | 1.0000 | 0.0058 |
| away_mofo_mm | 1.0000 | 0.0054 |
| away_run_mm | 1.0000 | 0.0026 |
| home_def_man | 1.0000 | 0.0757 |
| home_def_open | 1.0000 | 0.0675 |
| home_off_out_rate | 1.0000 | 0.0486 |
| away_def_man | 1.0000 | 0.0761 |
| away_def_open | 1.0000 | 0.0681 |
| away_off_out_rate | 1.0000 | 0.0496 |

## Conclusions

1. No improvement. Adding the coverage and run-direction matchup features does not make any production model more
   accurate on 2019-2024. Margin MAE changes are -0.009 to +0.025 points, none significant. Totals get slightly
   worse for Ridge (+0.05 and +0.07 points, significant) and are unchanged for XGBoost. The stack with matchup
   components is no better than stack_v2 (margin +0.008, total +0.040).
2. Nothing the line lacks. No candidate's (prediction - line) predicts (result - line) for spreads or totals
   (largest |t| = 1.03), and ATS / over-under hit rates are 48.3%-51.7%. Used directly, the three matchup edges
   do not predict result minus line either (largest |t| = 1.6, for coverage matchup on totals, wrong sign for a
   "better offence" story).
3. Both charting eras agree: no gain in the NGS era (2019-2022) or the FTN era (2023-2024).
4. The one visible change, margin bias falling from +0.48 to about -0.1, is not a matchup effect: the missing-value
   indicator for pre-2018 games acts as an era intercept and absorbs the drop in home-field advantage. It does
   not lower MAE.

Caveats: 6 scored seasons (1,675 games), so effects below about 0.05 points of MAE cannot be ruled out. Coverage
tags cover dropbacks only and change source in 2023 (centred per week to absorb it). Free data has no run-blocking
scheme tags (zone, gap, power, counter), so run direction (outside vs inside) stood in for them; a real blocking
scheme feature was not tested. Charting by NGS/FTN is itself imperfect.

Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0; coverage tags 2023 on charted by FTN, CC-BY-SA 4.0.
