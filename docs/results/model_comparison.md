# Model comparison: every model tested

Generated 2026-12-09 by `python scripts/experiments/totals_models_compare.py report` (experiment
`20261209-totals-models-01`, plan and pass rule frozen in `docs/methodology/experiment_log.md` before the first
scored run). Research only: paper picks, no wagers. Requested by Will on 2026-12-09, who found the older walk-forward
table out of date (it ended at ridge_v2, so it did not show the current default, ridge_v3, or any weather model).

**How to read it.** Every model is scored on the same 2,743 games: all test seasons 2015-2024 of the step-3
walk-forward (weekly refits, T = kickoff - 24h; the 2025 holdout and 2026 are never read). MAE is the average miss in
points, lower is better. "clean" columns use the seasons without known data gaps (2015, 2022-2024). Test rows of
every weather model use the weather recorded at the game, which is optimistic, but equally so for every weather
model, so the ranking among them is fair (the forecast-based version is in `experiments/weather_forecast_backtest.md`).
The nflverse closing line is a benchmark only. Nothing here beats the closing line.

## Findings

- The default, ridge_v3, stays. It has the lowest total MAE of the three registered production models (ridge_v3
  10.631, xgb_v2 10.661, ridge_v2 10.678), and no new candidate meets the pre-registered keep rule.
- XGBoost with weather (xgb_v3) ties ridge_v3 (-0.005, 95% CI [-0.067, +0.056]); weather helps xgb_v2 by 0.035.
  Shallower trees (-0.012) and pseudo-Huber loss (-0.019, 8/10 seasons) are slightly better than xgb_v3 but not
  significantly better than ridge_v3; deeper trees are worse (+0.055).
- Weather interactions for ridge (ridge_v3_int) add nothing (-0.006).
- The best blend, ridge_v3 + xgb_v3 (blend_rx3), is -0.024 [-0.056, +0.006] on totals, margin and log loss
  unchanged: suggestive, not enough to adopt. Adding Elo makes totals worse (+0.023).
- Every model, new and old, is behind the nflverse closing line on total MAE (10.444 vs best 10.607).
- The picks use 2015-2024 weather as recorded; with forecasts the weather gain is the same size
  (`experiments/weather_forecast_backtest.md`).

## 1. All models, same games, sorted by total MAE

| model_id | what it is | n_games | mae_total | rmse_total | mae_margin | bias_margin | logloss_win | clean_total | clean_margin |
|---|---|---|---|---|---|---|---|---|---|
| nflverse_line | BENCHMARK: nflverse closing line (capture time unknown, never a feature) | 2743 | 10.444 | 13.224 | 9.821 | 0.012 | 0.613 | 10.200 | 9.640 |
| blend_rx3 | equal-weight mean of ridge_v3 and xgb_v3 | 2743 | 10.607 | 13.445 | 10.112 | 0.503 | 0.632 | 10.372 | 9.913 |
| xgb_v3_huber | xgb_v3 with pseudo-Huber loss (robust to blowouts) | 2743 | 10.612 | 13.512 | 10.132 | 0.348 | 0.633 | 10.331 | 9.946 |
| blend_rx2 | equal-weight mean of ridge_v3 and xgb_v2 | 2743 | 10.618 | 13.472 | 10.109 | 0.490 | 0.632 | 10.385 | 9.911 |
| xgb_v3_shallow | xgb_v3, depth 2, 200 trees | 2743 | 10.619 | 13.471 | 10.143 | 0.448 | 0.632 | 10.388 | 9.941 |
| ridge_v3_int | ridge_v3 + weather x offence-EPA interactions | 2743 | 10.626 | 13.456 | 10.120 | 0.463 | 0.632 | 10.400 | 9.926 |
| xgb_v3 | xgb_v2 + game weather (same settings) | 2743 | 10.626 | 13.495 | 10.143 | 0.556 | 0.633 | 10.375 | 9.947 |
| ridge_v3 | ridge_v2 + game weather (DEFAULT pricing model since 2026-11-29) | 2743 | 10.631 | 13.457 | 10.119 | 0.450 | 0.632 | 10.408 | 9.921 |
| blend_rxe3 | equal-weight mean of ridge_v3, xgb_v3 and elo_v1 | 2743 | 10.654 | 13.509 | 10.109 | 0.180 | 0.631 | 10.391 | 9.897 |
| xgb_v2 | xgb_v1 + EPA form + starting-QB status | 2743 | 10.661 | 13.564 | 10.142 | 0.530 | 0.633 | 10.422 | 9.946 |
| ridge_v2 | ridge_v1 + nflverse EPA form + starting-QB status | 2743 | 10.678 | 13.560 | 10.110 | 0.306 | 0.631 | 10.389 | 9.899 |
| xgb_v3_deep | xgb_v3, depth 4, 300 trees, lr 0.02 | 2743 | 10.686 | 13.528 | 10.179 | 0.380 | 0.634 | 10.439 | 9.968 |
| xgb_v1 | XGBoost, same features, 100 shallow trees | 2743 | 10.773 | 13.660 | 10.190 | 0.523 | 0.635 | 10.484 | 9.998 |
| ridge_v1 | ridge on team form, Elo and Kalman features | 2743 | 10.792 | 13.650 | 10.144 | 0.419 | 0.634 | 10.520 | 9.949 |
| bayes_od_v1 | Bayesian offence/defence strengths, frozen | 2743 | 10.844 | 13.696 | 10.161 | -0.049 | 0.636 | 10.577 | 10.033 |
| elo_v1 | Elo ported from the original repo (the margin model to beat) | 2743 | 10.982 | 13.881 | 10.176 | -0.465 | 0.635 | 10.677 | 9.946 |
| constant_v1 | league-average constants (floor) | 2743 | 10.982 | 14.014 | 10.963 | 0.586 | 0.689 | 10.624 | 10.676 |
| kalman_gs_v1 | Kalman team ratings, frozen constants (margin only) | 2743 |  |  | 10.152 | -0.345 | 0.636 |  | 10.007 |

## 2. New candidates against the default (ridge_v3) and xgb_v2, paired tests

Difference in average miss (candidate minus baseline; negative means the candidate is better), paired by game with
a bootstrap that resamples whole season-weeks (2000 draws). "seasons_better" counts test seasons where the candidate's
average miss is lower than the baseline's.

| candidate | baseline | metric | n | diff [95% CI] | 99% CI | seasons_better |
|---|---|---|---|---|---|---|
| xgb_v3 | ridge_v3 | total | 2743 | -0.005 [-0.067, +0.056] | [-0.088, +0.071] | 6/10 |
| xgb_v3 | ridge_v3 | margin | 2743 | +0.025 [-0.028, +0.077] | [-0.042, +0.092] | 4/10 |
| xgb_v3 | ridge_v3 | logloss | 2734 | +0.001 [-0.002, +0.004] | [-0.004, +0.006] | 5/10 |
| xgb_v3 | xgb_v2 | total | 2743 | -0.035 [-0.074, +0.003] | [-0.089, +0.014] | 6/10 |
| xgb_v3 | xgb_v2 | margin | 2743 | +0.001 [-0.016, +0.019] | [-0.024, +0.023] | 6/10 |
| xgb_v3 | xgb_v2 | logloss | 2734 | +0.000 [-0.001, +0.001] | [-0.001, +0.001] | 5/10 |
| xgb_v3_shallow | ridge_v3 | total | 2743 | -0.012 [-0.071, +0.046] | [-0.095, +0.061] | 7/10 |
| xgb_v3_shallow | ridge_v3 | margin | 2743 | +0.024 [-0.030, +0.077] | [-0.046, +0.090] | 3/10 |
| xgb_v3_shallow | ridge_v3 | logloss | 2734 | -0.000 [-0.004, +0.003] | [-0.005, +0.004] | 5/10 |
| xgb_v3_shallow | xgb_v2 | total | 2743 | -0.042 [-0.083, -0.003] | [-0.097, +0.011] | 6/10 |
| xgb_v3_shallow | xgb_v2 | margin | 2743 | +0.001 [-0.027, +0.028] | [-0.038, +0.038] | 5/10 |
| xgb_v3_shallow | xgb_v2 | logloss | 2734 | -0.001 [-0.003, +0.000] | [-0.004, +0.001] | 7/10 |
| xgb_v3_deep | ridge_v3 | total | 2743 | +0.055 [-0.011, +0.119] | [-0.032, +0.134] | 4/10 |
| xgb_v3_deep | ridge_v3 | margin | 2743 | +0.061 [-0.007, +0.128] | [-0.029, +0.154] | 4/10 |
| xgb_v3_deep | ridge_v3 | logloss | 2734 | +0.001 [-0.003, +0.006] | [-0.005, +0.007] | 5/10 |
| xgb_v3_deep | xgb_v2 | total | 2743 | +0.025 [-0.031, +0.080] | [-0.048, +0.095] | 5/10 |
| xgb_v3_deep | xgb_v2 | margin | 2743 | +0.037 [-0.003, +0.082] | [-0.016, +0.095] | 4/10 |
| xgb_v3_deep | xgb_v2 | logloss | 2734 | +0.000 [-0.002, +0.003] | [-0.003, +0.004] | 4/10 |
| xgb_v3_huber | ridge_v3 | total | 2743 | -0.019 [-0.088, +0.048] | [-0.115, +0.068] | 8/10 |
| xgb_v3_huber | ridge_v3 | margin | 2743 | +0.013 [-0.039, +0.063] | [-0.057, +0.079] | 4/10 |
| xgb_v3_huber | ridge_v3 | logloss | 2734 | +0.001 [-0.002, +0.004] | [-0.003, +0.005] | 5/10 |
| xgb_v3_huber | xgb_v2 | total | 2743 | -0.049 [-0.093, -0.009] | [-0.106, +0.003] | 7/10 |
| xgb_v3_huber | xgb_v2 | margin | 2743 | -0.011 [-0.038, +0.017] | [-0.046, +0.028] | 9/10 |
| xgb_v3_huber | xgb_v2 | logloss | 2734 | -0.000 [-0.002, +0.001] | [-0.002, +0.002] | 6/10 |
| ridge_v3_int | ridge_v3 | total | 2743 | -0.006 [-0.026, +0.013] | [-0.034, +0.019] | 6/10 |
| ridge_v3_int | ridge_v3 | margin | 2743 | +0.001 [-0.006, +0.008] | [-0.008, +0.010] | 5/10 |
| ridge_v3_int | ridge_v3 | logloss | 2734 | +0.000 [-0.000, +0.000] | [-0.000, +0.000] | 4/10 |
| ridge_v3_int | xgb_v2 | total | 2743 | -0.035 [-0.107, +0.037] | [-0.126, +0.058] | 8/10 |
| ridge_v3_int | xgb_v2 | margin | 2743 | -0.023 [-0.074, +0.030] | [-0.090, +0.049] | 6/10 |
| ridge_v3_int | xgb_v2 | logloss | 2734 | -0.001 [-0.004, +0.002] | [-0.005, +0.003] | 5/10 |
| blend_rx3 | ridge_v3 | total | 2743 | -0.024 [-0.056, +0.006] | [-0.066, +0.014] | 6/10 |
| blend_rx3 | ridge_v3 | margin | 2743 | -0.007 [-0.033, +0.020] | [-0.043, +0.028] | 5/10 |
| blend_rx3 | ridge_v3 | logloss | 2734 | -0.001 [-0.002, +0.001] | [-0.003, +0.002] | 6/10 |
| blend_rx3 | xgb_v2 | total | 2743 | -0.054 [-0.102, -0.006] | [-0.116, +0.006] | 8/10 |
| blend_rx3 | xgb_v2 | margin | 2743 | -0.030 [-0.059, -0.001] | [-0.070, +0.009] | 7/10 |
| blend_rx3 | xgb_v2 | logloss | 2734 | -0.002 [-0.003, +0.000] | [-0.004, +0.001] | 7/10 |
| blend_rx2 | ridge_v3 | total | 2743 | -0.013 [-0.048, +0.023] | [-0.058, +0.032] | 6/10 |
| blend_rx2 | ridge_v3 | margin | 2743 | -0.010 [-0.037, +0.017] | [-0.046, +0.026] | 5/10 |
| blend_rx2 | ridge_v3 | logloss | 2734 | -0.001 [-0.002, +0.001] | [-0.003, +0.002] | 6/10 |
| blend_rx2 | xgb_v2 | total | 2743 | -0.042 [-0.077, -0.007] | [-0.089, +0.005] | 8/10 |
| blend_rx2 | xgb_v2 | margin | 2743 | -0.033 [-0.059, -0.006] | [-0.068, +0.002] | 7/10 |
| blend_rx2 | xgb_v2 | logloss | 2734 | -0.002 [-0.003, +0.000] | [-0.004, +0.001] | 7/10 |
| blend_rxe3 | ridge_v3 | total | 2743 | +0.023 [-0.028, +0.076] | [-0.044, +0.093] | 3/10 |
| blend_rxe3 | ridge_v3 | margin | 2743 | -0.010 [-0.041, +0.022] | [-0.051, +0.031] | 8/10 |
| blend_rxe3 | ridge_v3 | logloss | 2734 | -0.001 [-0.003, +0.001] | [-0.004, +0.002] | 7/10 |
| blend_rxe3 | xgb_v2 | total | 2743 | -0.007 [-0.058, +0.045] | [-0.079, +0.062] | 8/10 |
| blend_rxe3 | xgb_v2 | margin | 2743 | -0.033 [-0.072, +0.004] | [-0.085, +0.018] | 6/10 |
| blend_rxe3 | xgb_v2 | logloss | 2734 | -0.002 [-0.005, +0.000] | [-0.005, +0.001] | 7/10 |
| xgb_v2 | ridge_v3 | total | 2743 | +0.030 [-0.040, +0.100] | [-0.065, +0.119] | 3/10 |
| xgb_v2 | ridge_v3 | margin | 2743 | +0.023 [-0.028, +0.074] | [-0.048, +0.091] | 4/10 |
| xgb_v2 | ridge_v3 | logloss | 2734 | +0.001 [-0.002, +0.004] | [-0.003, +0.005] | 5/10 |
| ridge_v2 | ridge_v3 | total | 2743 | +0.047 [-0.006, +0.100] | [-0.028, +0.116] | 3/10 |
| ridge_v2 | ridge_v3 | margin | 2743 | -0.008 [-0.042, +0.026] | [-0.054, +0.041] | 7/10 |
| ridge_v2 | ridge_v3 | logloss | 2734 | -0.001 [-0.002, +0.001] | [-0.003, +0.001] | 7/10 |

### Pre-registered rule applied (total MAE vs ridge_v3)

Keep only if the 99% interval of candidate minus ridge_v3 total MAE is below 0 and the candidate wins in at least
7 of 10 seasons, with margin MAE and win log loss not worse (nine comparisons, hence 99%).

| candidate | total MAE diff vs ridge_v3 | 99% CI below 0 and 7+/10 seasons | margin and log loss not worse | decision |
|---|---|---|---|---|
| xgb_v3 | -0.005 | no | yes | discard (rule not met) |
| xgb_v3_shallow | -0.012 | no | yes | discard (rule not met) |
| xgb_v3_deep | +0.055 | no | yes | discard (rule not met) |
| xgb_v3_huber | -0.019 | no | yes | discard (rule not met) |
| ridge_v3_int | -0.006 | no | yes | discard (rule not met) |
| blend_rx3 | -0.024 | no | yes | discard (rule not met) |
| blend_rx2 | -0.013 | no | yes | discard (rule not met) |
| blend_rxe3 | +0.023 | no | yes | discard (rule not met) |

## 3. Other models tested earlier (each on its own game window, with the reference model from the same run)

These were run in earlier experiments. They are quoted from the linked reports, not re-run, and the windows differ
(the number of games is shown), so compare a row only with the reference rows of its own block.

| experiment | model | games | margin MAE | total MAE | win log loss | verdict at the time |
|---|---|---|---|---|---|---|
| recommendations (2015-24) | lgbm_v1 | 2,743 | 10.226 | 10.850 | 0.636 | worse than xgb on totals, dropped |
| recommendations (2015-24) | lgbm_epa_qb | 2,743 | 10.150 | 10.736 | 0.632 | dropped |
| recommendations (2015-24) | ridge_epa (EPA only) | 2,743 | 10.115 | 10.736 | 0.634 | folded into ridge_v2 |
| recommendations (2015-24) | ridge_qb (QB only) | 2,743 | 10.117 | 10.700 | 0.632 | folded into ridge_v2 |
| recommendations (2015-24) | ridge_epa_qb (= ridge_v2) | 2,743 | 10.109 | 10.678 | 0.631 | adopted as ridge_v2 |
| recommendations (2015-24) | xgb_epa_qb (= xgb_v2) | 2,743 | 10.143 | 10.663 | 0.633 | adopted as xgb_v2 |
| recommendations (2015-24) | bayes_od_fit (fitted strengths) | 2,743 | 10.151 | 10.813 | 0.636 | no gain over frozen |
| recommendations (2015-24) | kalman_gs_fit (fitted) | 2,743 | 10.196 | - | 0.637 | worse than frozen constants |
| EBM / NGBoost (2015-24) | EBM (season refit) | 2,743 | 10.133 | 10.666 | - | ties ridge_v2/xgb_v2, not adopted |
| EBM / NGBoost (2015-24) | NGBoost mean (season refit) | 2,743 | 10.161 | 10.695 | - | worse; per-game spread rejected |
| backup QB (2015-24) | ridge_v3 (reference) | 2,743 | 10.119 | 10.631 | 0.632 | |
| backup QB (2015-24) | ridge_v3_bq (+ backup-QB quality) | 2,743 | 10.130 | 10.634 | 0.632 | no gain, not adopted |
| stacking (2018-24) | stack_v2 (fitted weights) | 1,942 | 10.166 | 10.635 | 0.634 | no better than best single |
| stacking (2018-24) | stack_eq_v2 (equal weights) | 1,942 | 10.153 | 10.680 | 0.633 | |
| stacking (2018-24) | ridge_v2 / xgb_v2 (reference) | 1,942 | 10.156 / 10.197 | 10.652 / 10.640 | 0.633 / 0.635 | |
| weather (2019-24) | ridge_v2 (reference) | 1,675 | 10.182 | 10.590 | 0.635 | |
| weather (2019-24) | xgb_v2 (reference) | 1,675 | 10.213 | 10.596 | 0.637 | |
| weather (2019-24) | ridge_wx (= ridge_v3, recorded weather) | 1,675 | 10.190 | 10.518 | 0.636 | adopted as ridge_v3 |
| weather (2019-24) | xgb_wx (xgb_v2 + weather, recorded) | 1,675 | 10.206 | 10.534 | 0.637 | slightly behind ridge_wx |
| weather (2019-24) | ridge_wxfc (trained recorded, tested on forecasts) | 1,675 | 10.172 | 10.512 | 0.635 | forecast is as good as recorded |
| weather (2019-24) | xgb_wxfc (same with xgb) | 1,675 | 10.208 | 10.531 | 0.637 | |
| weather (2019-24) | ridge_fc (forecast for train and test) | 1,675 | 10.171 | 10.508 | 0.633 | |
| matchup (2019-24) | ridge_v2_mm (+ coverage / run-direction interactions) | 1,675 | 10.173 | 10.641 | 0.634 | worse totals, not adopted |
| matchup (2019-24) | ridge_v2_mmt (+ tendencies) | 1,675 | 10.184 | 10.661 | 0.636 | not adopted |
| matchup (2019-24) | xgb_v2_mmc (+ components) | 1,675 | 10.238 | 10.623 | 0.637 | not adopted |
| matchup (2019-24) | stack_v2_mm | 1,675 | 10.190 | 10.613 | 0.636 | not adopted |
| non-QB availability (2017-24) | ridge_v3 (reference) | 2,209 | 10.204 | 10.655 | 0.632 | |
| non-QB availability (2017-24) | ridge_v3_inj (injury-report absences) | 2,209 | 10.217 | 10.738 | 0.632 | worse totals, not adopted |
| non-QB availability (2017-24) | ridge_v3_miss (who actually played) | 2,209 | 10.206 | 10.693 | 0.631 | not adopted |
| market anchor (2016-24, 2,476 games) | ridge_v3 (reference) | 2,476 | 10.097 | 10.612 | - | |
| market anchor (2016-24, 2,476 games) | ridge_v3_pace (+ pace features) | 2,476 | 10.112 | 10.614 | - | no gain |
| market anchor (2016-24, 2,476 games) | ridge_v3_resid (result minus opening line) | 2,476 | 9.914 | 10.578 | - | margin gain only matches the opening line |
| market anchor (2016-24, 2,476 games) | ridge_v3_anch (shrunk toward the market) | 2,476 | 9.928 | 10.589 | - | in production as the anchor step |
| market anchor (2016-24, 2,476 games) | ridge_v2_open (honest at open, T = kickoff - 6 d) | 2,476 | 10.144 | 10.695 | - | early-line research only |

Sources: `experiments/recommendations_backtest.md`, `ebm_ngboost_backtest.md`, `backup_qb_backtest.md`,
`step4_stacking.md`, `experiments/weather_forecast_backtest.md`, `matchup_backtest.md`,
`availability_backtest.md`, `anchor_totals_backtest.md`.

## 4. Considered and not run

LightGBM and CatBoost with weather (LightGBM lost to XGBoost on totals in the 2026-11-25 run), neural nets and BART
(skipped by Will on 2026-11-26), a fitted-weight stack with weather (stack_v2 showed no gain over its best single
model), and any model tuned on the 2025 holdout (kept closed).
