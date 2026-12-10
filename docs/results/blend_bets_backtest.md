# Blend as a bettor: 2021-2024 bet-level backtest

Descriptive, post-hoc (requested by Will 2026-12-10, not pre-registered; follow-up to experiment
`20261209-totals-models-01`). Script: `scripts/experiments/blend_bets_backtest.py`. 1,139 games, seasons 2021-2024
only (2025 holdout and 2026 never read). Rule: bet the model's side of the nflverse closing total or spread when the
model is at least `min_edge` points from the line; 1 unit at the quoted closing price (-110 if missing); pushes
refunded. ROI 95% intervals bootstrap whole season-weeks. nflverse lines are a benchmark with unknown capture time,
and model weather is as recorded (optimistic for all weather models alike).

Total MAE on these games: line 10.285, blend_rx3 10.419, xgb_v3 10.428, ridge_v3 10.441, blend_rx2 10.448,
xgb_v2 10.505, elo_v1 10.787.

## Ridge_v3, xgb_v3 and the blend (blend_rx3), totals and spreads

| market | model | min_edge | bets | record | win_pct | units | roi_pct | roi_lo | roi_hi |
|---|---|---|---|---|---|---|---|---|---|
| total | ridge_v3 | 0.00 | 1139 | 566-560-13 | 50.27 | -37.42 | -3.29 | -8.41 | 2.09 |
| total | ridge_v3 | 1.00 | 805 | 410-387-8 | 51.44 | -8.57 | -1.07 | -7.04 | 5.34 |
| total | ridge_v3 | 2.00 | 495 | 249-242-4 | 50.71 | -11.90 | -2.40 | -9.70 | 5.20 |
| total | ridge_v3 | 3.00 | 286 | 148-136-2 | 52.11 | 0.78 | 0.27 | -8.26 | 8.70 |
| total | xgb_v3 | 0.00 | 1139 | 592-534-13 | 52.58 | 12.51 | 1.10 | -4.14 | 6.42 |
| total | xgb_v3 | 1.00 | 783 | 400-375-8 | 51.61 | -5.99 | -0.76 | -7.63 | 6.03 |
| total | xgb_v3 | 2.00 | 488 | 260-221-7 | 54.05 | 18.71 | 3.83 | -3.42 | 11.13 |
| total | xgb_v3 | 3.00 | 300 | 151-144-5 | 51.19 | -4.70 | -1.57 | -10.08 | 7.54 |
| total | blend_rx3 | 0.00 | 1139 | 582-544-13 | 51.69 | -6.42 | -0.56 | -5.82 | 4.59 |
| total | blend_rx3 | 1.00 | 795 | 410-378-7 | 52.03 | 0.28 | 0.04 | -6.34 | 6.29 |
| total | blend_rx3 | 2.00 | 466 | 234-228-4 | 50.65 | -12.37 | -2.66 | -10.56 | 5.36 |
| total | blend_rx3 | 3.00 | 254 | 129-122-3 | 51.39 | -3.15 | -1.24 | -11.02 | 9.02 |
| spread | ridge_v3 | 0.00 | 1139 | 548-559-32 | 49.50 | -51.36 | -4.51 | -9.31 | 0.09 |
| spread | ridge_v3 | 1.00 | 823 | 400-401-22 | 49.94 | -30.87 | -3.75 | -9.80 | 2.40 |
| spread | ridge_v3 | 2.00 | 569 | 286-270-13 | 51.44 | -5.11 | -0.90 | -8.67 | 6.98 |
| spread | ridge_v3 | 3.00 | 365 | 187-170-8 | 52.38 | 2.54 | 0.70 | -9.58 | 11.12 |
| spread | xgb_v3 | 0.00 | 1139 | 542-565-32 | 48.96 | -62.40 | -5.48 | -10.33 | -0.27 |
| spread | xgb_v3 | 1.00 | 839 | 405-412-22 | 49.57 | -36.14 | -4.31 | -10.46 | 1.63 |
| spread | xgb_v3 | 2.00 | 572 | 286-270-16 | 51.44 | -5.02 | -0.88 | -8.81 | 7.16 |
| spread | xgb_v3 | 3.00 | 363 | 189-167-7 | 53.09 | 7.66 | 2.11 | -7.60 | 12.41 |
| spread | blend_rx3 | 0.00 | 1139 | 552-555-32 | 49.86 | -43.13 | -3.79 | -8.66 | 1.19 |
| spread | blend_rx3 | 1.00 | 815 | 390-402-23 | 49.24 | -40.20 | -4.93 | -11.02 | 0.80 |
| spread | blend_rx3 | 2.00 | 546 | 271-263-12 | 50.75 | -12.28 | -2.25 | -10.33 | 6.33 |
| spread | blend_rx3 | 3.00 | 352 | 178-164-10 | 52.05 | 0.24 | 0.07 | -10.97 | 10.76 |

All models, including blend_rx2, xgb_v2 and elo_v1, are in `data/processed/blend_bets_backtest.csv` (not tracked).

## Totals at edge >= 1 by season (ridge_v3 vs blend_rx3)

| model | season | bets | units | roi_pct |
|---|---|---|---|---|
| ridge_v3 | 2021 | 207 | -0.87 | -0.42 |
| ridge_v3 | 2022 | 197 | 0.94 | 0.48 |
| ridge_v3 | 2023 | 216 | -11.34 | -5.25 |
| ridge_v3 | 2024 | 185 | 2.69 | 1.46 |
| blend_rx3 | 2021 | 193 | -1.77 | -0.92 |
| blend_rx3 | 2022 | 198 | 4.98 | 2.52 |
| blend_rx3 | 2023 | 217 | -3.80 | -1.75 |
| blend_rx3 | 2024 | 187 | 0.87 | 0.46 |

## Reading

No model/threshold has an ROI interval clearly above zero. The blend's totals ROI is -0.6% (all bets), 0.0% (edge >= 1),
-2.7% (edge >= 2), against ridge_v3's -3.3%, -1.1%, -2.4%. These gaps are far inside the noise (intervals are about
+/-6 points wide), and the ordering flips by threshold. The blend is slightly more accurate than ridge_v3 on these
games but still 0.13 points behind the closing total, so it does not turn that into a betting edge.
