# Market-anchored model and totals dispersion backtest (research)

Generated 2026-11-29 22:20 UTC by `python scripts/experiments/anchor_backtest.py` (OOF from `anchor_oof.py`). Scored games: 2,476 from 2016-2024 with an opening line (AusSportsBetting: Pinnacle to Feb 2018, bet365 after), the nflverse closing line and every model's walk-forward prediction. 2025 (holdout) and 2026 were not read. Pre-registered tests and settings are in the script docstrings; Bonferroni over 5 primary tests (99% intervals).

Models: `ridge_v3` = production default (T = kickoff - 24h); `ridge_v3_pace` = + pace / play volume / pass rate / total SD; `ridge_v3_resid` = predicts result minus opening line; `ridge_v2_open` = honest at open (T = kickoff - 6 days, no weather); `*_anch` = opening line + w x (model - opening line), w tuned on earlier seasons only. `open` / `close` = the market numbers themselves.

## Accuracy and spread of predictions

Slope = OLS slope of the actual result on the prediction: 1.0 means the predictions spread out the right amount, above 1 means too compressed. Actual totals SD = 13.93, actual margin SD = 14.16.

| predictor | MAE margin | bias margin | SD pred margin | slope margin | MAE total | bias total | SD pred total | slope total |
|---|---|---|---|---|---|---|---|---|
| open | 9.910 | -0.058 | 5.662 | 1.035 | 10.641 | -0.018 | 4.187 | 0.878 |
| close | 9.789 | 0.044 | 6.045 | 1.020 | 10.440 | 0.312 | 4.462 | 0.984 |
| naive | 10.973 | 0.088 | 1.025 | 0.428 | 10.977 | 0.106 | 1.520 | 0.595 |
| ridge_v3 | 10.097 | -0.415 | 5.319 | 1.039 | 10.612 | 0.137 | 3.640 | 0.990 |
| ridge_v3_pace | 10.112 | -0.529 | 5.314 | 1.037 | 10.614 | -0.003 | 3.770 | 0.955 |
| ridge_v3_resid | 9.914 | 0.159 | 5.955 | 0.987 | 10.578 | 0.043 | 4.340 | 0.903 |
| ridge_v2_open | 10.144 | -0.212 | 5.351 | 0.992 | 10.695 | 0.256 | 3.314 | 0.903 |
| ridge_v3_anch | 9.928 | -0.130 | 5.484 | 1.072 | 10.589 | 0.023 | 3.846 | 0.992 |
| ridge_v3_pace_anch | 9.930 | -0.179 | 5.485 | 1.071 | 10.587 | -0.000 | 3.838 | 0.994 |
| ridge_v2_open_anch | 9.919 | -0.068 | 5.491 | 1.069 | 10.630 | -0.014 | 4.098 | 0.902 |

## Primary tests (pre-registered)

P1-P3: change in absolute error, points per game (negative = better). P4-P5: mean closing-line value in points of bets at the opening number (positive = the line moved our way).

| test | n | estimate | 99% CI | one-sided boot p | passes |
|---|---|---|---|---|---|
| P1 anchored margin | 2,476 | -0.169 | [-0.254, -0.080] | 0.000 | yes |
| P2 anchored total | 2,476 | -0.023 | [-0.118, 0.074] | 0.266 | no |
| P3 pace total | 2,476 | 0.002 | [-0.058, 0.064] | 0.492 | no |
| P4 open-bet CLV spreads | 264 | 0.288 | [-0.102, 0.674] | 0.030 | no |
| P5 open-bet CLV totals | 9 | 0.722 | [-1.571, 5.216] | 0.325 | no |

## Betting at the opening number, graded at -110 and against the close

CLV pts = how far the closing number moved in the bet's favour (positive = beat the close). Note: ridge_v3 / ridge_v3_pace / ridge_v3_resid use information up to 24 h before kickoff, which is not known when the line opens, so their open-bet results are optimistic; ridge_v2_open is the honest one. `naive` (control, added after the first look) bets toward the league-average margin / total, so it shows how much CLV comes just from opening lines drifting back toward the middle.

| predictor | market | edge >= | bets | W-L-P | win% | ROI% | CLV pts | CLV 95% CI | beat close% | worse% |
|---|---|---|---|---|---|---|---|---|---|---|
| naive | spread | 0.00 | 2,476 | 1241-1180-55 | 51.26 | -2.09 | -0.01 | [-0.09, 0.07] | 40.19 | 41.92 |
| naive | spread | 1.00 | 2,123 | 1057-1023-43 | 50.82 | -2.92 | -0.02 | [-0.11, 0.06] | 40.27 | 42.96 |
| naive | spread | 2.00 | 1,822 | 901-882-39 | 50.53 | -3.45 | 0.02 | [-0.08, 0.11] | 40.40 | 42.81 |
| naive | total | 0.00 | 2,476 | 1263-1169-44 | 51.93 | -0.84 | 0.12 | [0.03, 0.20] | 47.09 | 42.57 |
| naive | total | 1.00 | 1,985 | 1019-931-35 | 52.26 | -0.23 | 0.18 | [0.08, 0.27] | 47.81 | 41.71 |
| naive | total | 2.00 | 1,529 | 776-728-25 | 51.60 | -1.47 | 0.26 | [0.14, 0.37] | 49.51 | 40.48 |
| ridge_v3 | spread | 0.00 | 2,476 | 1250-1171-55 | 51.63 | -1.40 | 0.34 | [0.26, 0.43] | 47.13 | 34.98 |
| ridge_v3 | spread | 1.00 | 1,698 | 860-798-40 | 51.87 | -0.95 | 0.44 | [0.32, 0.55] | 48.70 | 33.98 |
| ridge_v3 | spread | 2.00 | 1,084 | 561-497-26 | 53.02 | 1.20 | 0.60 | [0.46, 0.75] | 51.20 | 30.63 |
| ridge_v3 | total | 0.00 | 2,476 | 1319-1113-44 | 54.24 | 3.48 | 0.66 | [0.58, 0.74] | 57.19 | 32.47 |
| ridge_v3 | total | 1.00 | 1,754 | 945-780-29 | 54.78 | 4.51 | 0.85 | [0.75, 0.95] | 60.72 | 29.08 |
| ridge_v3 | total | 2.00 | 1,131 | 626-486-19 | 56.29 | 7.35 | 1.05 | [0.93, 1.19] | 64.46 | 25.20 |
| ridge_v3_pace | spread | 0.00 | 2,476 | 1229-1192-55 | 50.76 | -3.02 | 0.32 | [0.24, 0.41] | 46.41 | 35.70 |
| ridge_v3_pace | spread | 1.00 | 1,713 | 865-809-39 | 51.67 | -1.32 | 0.43 | [0.32, 0.54] | 48.45 | 34.03 |
| ridge_v3_pace | spread | 2.00 | 1,084 | 560-497-27 | 52.98 | 1.12 | 0.57 | [0.43, 0.72] | 51.01 | 31.46 |
| ridge_v3_pace | total | 0.00 | 2,476 | 1299-1133-44 | 53.41 | 1.93 | 0.67 | [0.58, 0.75] | 57.67 | 31.99 |
| ridge_v3_pace | total | 1.00 | 1,730 | 924-779-27 | 54.26 | 3.53 | 0.91 | [0.80, 1.02] | 62.43 | 27.57 |
| ridge_v3_pace | total | 2.00 | 1,107 | 613-477-17 | 56.24 | 7.25 | 1.13 | [1.01, 1.26] | 66.40 | 24.48 |
| ridge_v3_resid | spread | 0.00 | 2,476 | 1265-1156-55 | 52.25 | -0.24 | 0.15 | [0.05, 0.23] | 44.31 | 37.80 |
| ridge_v3_resid | spread | 1.00 | 476 | 239-220-17 | 52.07 | -0.57 | 0.31 | [0.13, 0.50] | 49.58 | 33.82 |
| ridge_v3_resid | spread | 2.00 | 78 | 44-31-3 | 58.67 | 11.54 | 0.59 | [0.05, 1.11] | 57.69 | 29.49 |
| ridge_v3_resid | total | 0.00 | 2,476 | 1310-1122-44 | 53.87 | 2.78 | 0.29 | [0.20, 0.38] | 50.85 | 38.81 |
| ridge_v3_resid | total | 1.00 | 1,207 | 663-526-18 | 55.76 | 6.36 | 0.55 | [0.42, 0.68] | 55.51 | 34.30 |
| ridge_v3_resid | total | 2.00 | 572 | 315-248-9 | 55.95 | 6.71 | 0.69 | [0.52, 0.87] | 56.47 | 32.69 |
| ridge_v2_open | spread | 0.00 | 2,476 | 1258-1163-55 | 51.96 | -0.78 | 0.21 | [0.13, 0.30] | 44.35 | 37.76 |
| ridge_v2_open | spread | 1.00 | 1,773 | 899-832-42 | 51.94 | -0.83 | 0.22 | [0.12, 0.32] | 44.73 | 37.56 |
| ridge_v2_open | spread | 2.00 | 1,120 | 579-518-23 | 52.78 | 0.75 | 0.32 | [0.19, 0.46] | 45.27 | 35.36 |
| ridge_v2_open | total | 0.00 | 2,476 | 1273-1159-44 | 52.34 | -0.07 | 0.44 | [0.34, 0.53] | 53.47 | 36.19 |
| ridge_v2_open | total | 1.00 | 1,721 | 904-786-31 | 53.49 | 2.08 | 0.57 | [0.46, 0.68] | 55.90 | 33.59 |
| ridge_v2_open | total | 2.00 | 1,133 | 603-511-19 | 54.13 | 3.28 | 0.68 | [0.54, 0.81] | 57.72 | 31.33 |
| ridge_v3_anch | spread | 0.00 | 2,476 | 1250-1171-55 | 51.63 | -1.40 | 0.34 | [0.26, 0.43] | 47.13 | 34.98 |
| ridge_v3_anch | spread | 1.00 | 391 | 196-188-7 | 51.04 | -2.51 | 0.59 | [0.32, 0.84] | 52.69 | 30.18 |
| ridge_v3_anch | spread | 2.00 | 95 | 43-51-1 | 45.74 | -12.54 | 0.48 | [-0.05, 1.02] | 52.63 | 35.79 |
| ridge_v3_anch | total | 0.00 | 2,476 | 1319-1113-44 | 54.24 | 3.48 | 0.66 | [0.57, 0.74] | 57.19 | 32.47 |
| ridge_v3_anch | total | 1.00 | 669 | 374-287-8 | 56.58 | 7.92 | 1.30 | [1.12, 1.49] | 69.06 | 22.12 |
| ridge_v3_anch | total | 2.00 | 92 | 57-35-0 | 61.96 | 18.28 | 2.27 | [1.78, 2.79] | 84.78 | 8.70 |
| ridge_v3_pace_anch | spread | 0.00 | 2,476 | 1229-1192-55 | 50.76 | -3.02 | 0.32 | [0.24, 0.40] | 46.41 | 35.70 |
| ridge_v3_pace_anch | spread | 1.00 | 356 | 181-168-7 | 51.86 | -0.97 | 0.50 | [0.22, 0.78] | 50.56 | 31.74 |
| ridge_v3_pace_anch | spread | 2.00 | 78 | 35-41-2 | 46.05 | -11.77 | 0.49 | [-0.16, 1.15] | 55.13 | 29.49 |
| ridge_v3_pace_anch | total | 0.00 | 2,476 | 1299-1133-44 | 53.41 | 1.93 | 0.67 | [0.59, 0.76] | 57.67 | 31.99 |
| ridge_v3_pace_anch | total | 1.00 | 755 | 429-313-13 | 57.82 | 10.20 | 1.32 | [1.16, 1.49] | 70.73 | 21.72 |
| ridge_v3_pace_anch | total | 2.00 | 145 | 89-55-1 | 61.81 | 17.87 | 2.07 | [1.66, 2.48] | 79.31 | 13.10 |
| ridge_v2_open_anch | spread | 0.00 | 2,476 | 1258-1163-55 | 51.96 | -0.78 | 0.21 | [0.12, 0.29] | 44.35 | 37.76 |
| ridge_v2_open_anch | spread | 1.00 | 264 | 130-130-4 | 50.00 | -4.48 | 0.29 | [0.01, 0.56] | 45.83 | 35.98 |
| ridge_v2_open_anch | spread | 2.00 | 49 | 21-27-1 | 43.75 | -16.14 | -0.20 | [-1.03, 0.68] | 36.73 | 46.94 |
| ridge_v2_open_anch | total | 0.00 | 1,942 | 1008-898-36 | 52.89 | 0.95 | 0.46 | [0.36, 0.58] | 54.02 | 36.05 |
| ridge_v2_open_anch | total | 1.00 | 9 | 6-3-0 | 66.67 | 27.27 | 0.72 | [-1.17, 4.21] | 44.44 | 55.56 |
| ridge_v2_open_anch | total | 2.00 | 0 | 0-0-0 | 0.00 |  |  |  |  |  |

## Open-bet results by source of the opening line (edge >= 1)

| era | predictor | market | bets | W-L-P | win% | ROI% | CLV pts | CLV 95% CI | beat close% | worse% |
|---|---|---|---|---|---|---|---|---|---|---|
| Pinnacle 2016-17 | naive | spread | 448 | 221-219-8 | 50.23 | -4.04 | 0.14 | [-0.04, 0.34] | 43.30 | 36.61 |
| Pinnacle 2016-17 | naive | total | 430 | 230-192-8 | 54.50 | 3.97 | 0.11 | [-0.05, 0.29] | 44.42 | 42.79 |
| Pinnacle 2016-17 | ridge_v2_open | spread | 387 | 204-176-7 | 53.68 | 2.44 | 0.18 | [-0.04, 0.39] | 45.99 | 34.37 |
| Pinnacle 2016-17 | ridge_v2_open | total | 366 | 185-174-7 | 51.53 | -1.59 | 0.44 | [0.27, 0.62] | 52.73 | 35.25 |
| Pinnacle 2016-17 | ridge_v3 | spread | 365 | 189-169-7 | 52.79 | 0.77 | 0.29 | [0.08, 0.47] | 45.48 | 33.70 |
| Pinnacle 2016-17 | ridge_v3 | total | 373 | 194-174-5 | 52.72 | 0.63 | 0.54 | [0.36, 0.72] | 54.69 | 31.37 |
| bet365 2018-24 | naive | spread | 1,675 | 836-804-35 | 50.98 | -2.63 | -0.06 | [-0.16, 0.03] | 39.46 | 44.66 |
| bet365 2018-24 | naive | total | 1,555 | 789-739-27 | 51.64 | -1.40 | 0.20 | [0.09, 0.31] | 48.75 | 41.41 |
| bet365 2018-24 | ridge_v2_open | spread | 1,386 | 695-656-35 | 51.44 | -1.74 | 0.23 | [0.11, 0.35] | 44.37 | 38.46 |
| bet365 2018-24 | ridge_v2_open | total | 1,355 | 719-612-24 | 54.02 | 3.07 | 0.60 | [0.47, 0.73] | 56.75 | 33.14 |
| bet365 2018-24 | ridge_v3 | spread | 1,333 | 671-629-33 | 51.62 | -1.43 | 0.48 | [0.36, 0.61] | 49.59 | 34.06 |
| bet365 2018-24 | ridge_v3 | total | 1,381 | 751-606-24 | 55.34 | 5.56 | 0.93 | [0.82, 1.05] | 62.35 | 28.46 |

## Betting at the closing number (the old test), -110

Break-even is 52.4%.

| predictor | market | edge >= | bets | W-L-P | win% | ROI% |
|---|---|---|---|---|---|---|
| ridge_v3 | spread | 0.00 | 2,476 | 1229-1183-64 | 50.95 | -2.65 |
| ridge_v3 | spread | 1.00 | 1,747 | 861-846-40 | 50.44 | -3.62 |
| ridge_v3 | spread | 2.00 | 1,171 | 588-556-27 | 51.40 | -1.83 |
| ridge_v3 | total | 0.00 | 2,476 | 1244-1209-23 | 50.71 | -3.15 |
| ridge_v3 | total | 1.00 | 1,739 | 879-847-13 | 50.93 | -2.75 |
| ridge_v3 | total | 2.00 | 1,134 | 578-549-7 | 51.29 | -2.08 |
| ridge_v3_pace | spread | 0.00 | 2,476 | 1215-1197-64 | 50.37 | -3.73 |
| ridge_v3_pace | spread | 1.00 | 1,776 | 874-858-44 | 50.46 | -3.57 |
| ridge_v3_pace | spread | 2.00 | 1,163 | 575-561-27 | 50.62 | -3.29 |
| ridge_v3_pace | total | 0.00 | 2,476 | 1235-1218-23 | 50.35 | -3.85 |
| ridge_v3_pace | total | 1.00 | 1,733 | 870-845-18 | 50.73 | -3.12 |
| ridge_v3_pace | total | 2.00 | 1,081 | 537-534-10 | 50.14 | -4.24 |
| ridge_v3_resid | spread | 0.00 | 2,476 | 1231-1181-64 | 51.04 | -2.50 |
| ridge_v3_resid | spread | 1.00 | 1,295 | 658-611-26 | 51.85 | -0.99 |
| ridge_v3_resid | spread | 2.00 | 650 | 340-299-11 | 53.21 | 1.55 |
| ridge_v3_resid | total | 0.00 | 2,476 | 1239-1214-23 | 50.51 | -3.54 |
| ridge_v3_resid | total | 1.00 | 1,649 | 826-809-14 | 50.52 | -3.52 |
| ridge_v3_resid | total | 2.00 | 968 | 498-461-9 | 51.93 | -0.85 |
| ridge_v2_open | spread | 0.00 | 2,476 | 1237-1175-64 | 51.29 | -2.04 |
| ridge_v2_open | spread | 1.00 | 1,821 | 918-860-43 | 51.63 | -1.40 |
| ridge_v2_open | spread | 2.00 | 1,271 | 643-601-27 | 51.69 | -1.29 |
| ridge_v2_open | total | 0.00 | 2,476 | 1218-1235-23 | 49.65 | -5.16 |
| ridge_v2_open | total | 1.00 | 1,807 | 910-882-15 | 50.78 | -3.03 |
| ridge_v2_open | total | 2.00 | 1,234 | 619-604-11 | 50.61 | -3.34 |
| ridge_v3_anch | spread | 0.00 | 2,476 | 1214-1198-64 | 50.33 | -3.81 |
| ridge_v3_anch | spread | 1.00 | 1,310 | 652-624-34 | 51.10 | -2.39 |
| ridge_v3_anch | spread | 2.00 | 620 | 313-295-12 | 51.48 | -1.69 |
| ridge_v3_anch | total | 0.00 | 2,476 | 1218-1235-23 | 49.65 | -5.16 |
| ridge_v3_anch | total | 1.00 | 1,452 | 700-739-13 | 48.64 | -7.07 |
| ridge_v3_anch | total | 2.00 | 659 | 317-336-6 | 48.55 | -7.26 |
| ridge_v3_pace_anch | spread | 0.00 | 2,476 | 1200-1212-64 | 49.75 | -4.89 |
| ridge_v3_pace_anch | spread | 1.00 | 1,314 | 651-627-36 | 50.94 | -2.68 |
| ridge_v3_pace_anch | spread | 2.00 | 622 | 313-298-11 | 51.23 | -2.16 |
| ridge_v3_pace_anch | total | 0.00 | 2,476 | 1221-1232-23 | 49.78 | -4.93 |
| ridge_v3_pace_anch | total | 1.00 | 1,434 | 687-734-13 | 48.35 | -7.63 |
| ridge_v3_pace_anch | total | 2.00 | 666 | 315-347-4 | 47.58 | -9.10 |
| ridge_v2_open_anch | spread | 0.00 | 2,476 | 1239-1173-64 | 51.37 | -1.88 |
| ridge_v2_open_anch | spread | 1.00 | 1,274 | 638-603-33 | 51.41 | -1.81 |
| ridge_v2_open_anch | spread | 2.00 | 614 | 312-290-12 | 51.83 | -1.04 |
| ridge_v2_open_anch | total | 0.00 | 2,413 | 1190-1200-23 | 49.79 | -4.90 |
| ridge_v2_open_anch | total | 1.00 | 1,541 | 749-777-15 | 49.08 | -6.24 |
| ridge_v2_open_anch | total | 2.00 | 744 | 344-392-8 | 46.74 | -10.65 |

## By season (bets at open, edge >= 1)

| season | ridge_v2_open_anch spr CLV | ridge_v2_open_anch spr win% | ridge_v2_open_anch spr n | ridge_v2_open spr CLV | ridge_v2_open spr win% | ridge_v2_open spr n | ridge_v2_open tot CLV | ridge_v2_open tot win% | ridge_v2_open tot n | ridge_v3_anch spr CLV | ridge_v3_anch spr win% | ridge_v3_anch spr n | ridge_v3_anch tot CLV | ridge_v3_anch tot win% | ridge_v3_anch tot n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 0.35 | 52.53 | 100 | 0.17 | 50.54 | 188 | 0.25 | 48.62 | 183 | 0.48 | 48.87 | 136 | 0.51 | 41.38 | 58 |
| 2017 | 0.35 | 53.95 | 78 | 0.19 | 56.63 | 199 | 0.62 | 54.49 | 183 | 0.28 | 51.06 | 96 |  | 0.00 | 0 |
| 2018 | 0.23 | 57.14 | 22 | 0.25 | 51.22 | 212 | 0.55 | 58.71 | 204 | 0.33 | 62.50 | 24 | 1.26 | 61.63 | 86 |
| 2019 | -0.16 | 41.94 | 31 | 0.05 | 49.44 | 183 | 0.32 | 50.79 | 193 | 0.28 | 45.71 | 36 | 1.25 | 52.44 | 82 |
| 2020 | -0.05 | 27.27 | 11 | 0.31 | 53.97 | 197 | 0.94 | 54.21 | 197 | 0.39 | 42.11 | 19 | 1.50 | 56.45 | 63 |
| 2021 | -0.40 | 40.00 | 10 | -0.18 | 48.39 | 188 | 0.15 | 49.01 | 207 | -0.41 | 25.00 | 16 | 0.97 | 54.02 | 90 |
| 2022 | 5.00 | 50.00 | 2 | 0.48 | 57.56 | 210 | 0.58 | 55.00 | 183 | 3.90 | 80.00 | 5 | 1.75 | 60.66 | 62 |
| 2023 | 0.50 | 0.00 | 1 | 0.48 | 47.89 | 193 | 1.13 | 55.79 | 192 | 3.15 | 76.47 | 17 | 1.61 | 65.77 | 113 |
| 2024 | 0.78 | 44.44 | 9 | 0.15 | 51.02 | 203 | 0.58 | 54.75 | 179 | 1.08 | 56.10 | 42 | 1.38 | 54.39 | 115 |

## Blend weights w (share of the model's disagreement with the opening line kept)

| season | ridge_v2_open margin | ridge_v2_open total | ridge_v3 margin | ridge_v3 total | ridge_v3_pace margin | ridge_v3_pace total |
|---|---|---|---|---|---|---|
| 2016 | 0.41 | 0.00 | 0.60 | 0.34 | 0.59 | 0.43 |
| 2017 | 0.33 | 0.00 | 0.43 | 0.03 | 0.46 | 0.11 |
| 2018 | 0.21 | 0.01 | 0.23 | 0.31 | 0.21 | 0.39 |
| 2019 | 0.23 | 0.05 | 0.27 | 0.33 | 0.24 | 0.40 |
| 2020 | 0.16 | 0.08 | 0.22 | 0.32 | 0.20 | 0.37 |
| 2021 | 0.15 | 0.07 | 0.22 | 0.33 | 0.20 | 0.33 |
| 2022 | 0.11 | 0.06 | 0.14 | 0.33 | 0.12 | 0.35 |
| 2023 | 0.12 | 0.12 | 0.18 | 0.40 | 0.16 | 0.42 |
| 2024 | 0.15 | 0.18 | 0.22 | 0.46 | 0.20 | 0.48 |

## Totals pricing calibration (Student-t, as used for pricing)

P(over) at the closing total. A useful model beats the 0.5 coin on Brier/logloss and has slope near 1 (slope < 1 = over-confident).

| predictor | games | SD of P(over) | Brier | Brier (0.5) | logloss | logloss (0.5) | slope y~P(over) |
|---|---|---|---|---|---|---|---|
| ridge_v3 | 2,453 | 0.081 | 0.255 | 0.250 | 0.704 | 0.693 | 0.124 |
| ridge_v3_pace | 2,453 | 0.078 | 0.255 | 0.250 | 0.704 | 0.693 | 0.116 |
| ridge_v3_resid | 2,187 | 0.075 | 0.255 | 0.250 | 0.703 | 0.693 | 0.118 |
| ridge_v2_open | 2,453 | 0.089 | 0.258 | 0.250 | 0.709 | 0.693 | 0.023 |
| ridge_v3_anch | 2,187 | 0.058 | 0.254 | 0.250 | 0.702 | 0.693 | -0.051 |
| ridge_v2_open_anch | 2,187 | 0.062 | 0.256 | 0.250 | 0.705 | 0.693 | -0.188 |

| predictor | P(over) bin | games | mean P(over) | actual over% |
|---|---|---|---|---|
| ridge_v3 | 0.00-0.40 | 223 | 0.360 | 47.982 |
| ridge_v3 | 0.40-0.45 | 394 | 0.426 | 46.954 |
| ridge_v3 | 0.45-0.50 | 526 | 0.477 | 48.289 |
| ridge_v3 | 0.50-0.55 | 602 | 0.524 | 47.674 |
| ridge_v3 | 0.55-0.60 | 414 | 0.573 | 51.208 |
| ridge_v3 | 0.60-1.00 | 294 | 0.639 | 50.340 |
| ridge_v3_pace | 0.00-0.40 | 187 | 0.361 | 43.850 |
| ridge_v3_pace | 0.40-0.45 | 364 | 0.428 | 50.275 |
| ridge_v3_pace | 0.45-0.50 | 544 | 0.476 | 47.978 |
| ridge_v3_pace | 0.50-0.55 | 614 | 0.524 | 49.349 |
| ridge_v3_pace | 0.55-0.60 | 438 | 0.572 | 47.032 |
| ridge_v3_pace | 0.60-1.00 | 306 | 0.639 | 51.634 |
| ridge_v3_resid | 0.00-0.40 | 162 | 0.367 | 46.914 |
| ridge_v3_resid | 0.40-0.45 | 298 | 0.427 | 48.993 |
| ridge_v3_resid | 0.45-0.50 | 525 | 0.476 | 46.667 |
| ridge_v3_resid | 0.50-0.55 | 605 | 0.525 | 46.116 |
| ridge_v3_resid | 0.55-0.60 | 353 | 0.573 | 51.841 |
| ridge_v3_resid | 0.60-1.00 | 244 | 0.637 | 50.000 |
| ridge_v2_open | 0.00-0.40 | 310 | 0.356 | 48.387 |
| ridge_v2_open | 0.40-0.45 | 379 | 0.428 | 47.230 |
| ridge_v2_open | 0.45-0.50 | 522 | 0.477 | 50.575 |
| ridge_v2_open | 0.50-0.55 | 517 | 0.524 | 47.582 |
| ridge_v2_open | 0.55-0.60 | 393 | 0.573 | 50.636 |
| ridge_v2_open | 0.60-1.00 | 332 | 0.645 | 46.687 |
| ridge_v3_anch | 0.00-0.40 | 42 | 0.381 | 42.857 |
| ridge_v3_anch | 0.40-0.45 | 270 | 0.429 | 52.963 |
| ridge_v3_anch | 0.45-0.50 | 654 | 0.477 | 45.413 |
| ridge_v3_anch | 0.50-0.55 | 711 | 0.524 | 49.367 |
| ridge_v3_anch | 0.55-0.60 | 389 | 0.570 | 47.815 |
| ridge_v3_anch | 0.60-1.00 | 121 | 0.641 | 46.281 |
| ridge_v2_open_anch | 0.00-0.40 | 63 | 0.378 | 49.206 |
| ridge_v2_open_anch | 0.40-0.45 | 268 | 0.430 | 50.373 |
| ridge_v2_open_anch | 0.45-0.50 | 626 | 0.476 | 46.805 |
| ridge_v2_open_anch | 0.50-0.55 | 709 | 0.525 | 50.071 |
| ridge_v2_open_anch | 0.55-0.60 | 362 | 0.572 | 47.238 |
| ridge_v2_open_anch | 0.60-1.00 | 159 | 0.638 | 41.509 |

## Totals sigma check

| predictor | RMSE total | t scale (fit pre-2024) | t df | 80% interval coverage |
|---|---|---|---|---|
| ridge_v3 | 13.454 | 13.081 | 30.107 | 0.811 |
| ridge_v3_pace | 13.456 | 13.148 | 36.015 | 0.809 |
| ridge_v3_resid | 13.372 | 13.117 | 40.648 | 0.810 |
| ridge_v3_anch | 13.395 | 13.067 | 33.187 | 0.809 |
| close | 13.222 | 12.739 | 24.363 | 0.810 |


Runtime 12s.
