# Winner picking: every model on straight-up picks and the moneyline

Research only (2026-12-10, requested by Will). No production or picks-page change. Scripts: `scripts/experiments/winner_picking_gen.py`, `winner_picking.py`, `winner_picking_report.py`; numbers in `docs/results/winner_picking.csv`; charts `winner_su_chart.png`, `winner_roi_all_chart.png`, `winner_roi_disagree_chart.png` (in /mnt/project-files/market-hawk/reports/).

## Short version

- **No model picks winners better than just picking the favorite.** In 2021-24 the favorite won 66.6% of games (757-379). The 28 real models (excluding constant_v1, which is "always home") won between 62.2% and 64.5%; ridge_v3 63.7%, the best (tabpfn_v2) 64.5%. In 2026 weeks 1-13 the favorite won 67.7% (130-62) and models won 58.3% to 63.5%.
- The models agree with the favorite in about 83% of games. The gap comes from the ~170-200 games per model (2026: 32-53) where the model picks the underdog: it wins only 36-43% of those (2026: 25-39%), while the break-even for those picks at the moneyline is 43-45% (2026: 40-43%).
- **Moneyline profit: nothing makes money.** 1 unit on every pick loses 2-7% for every model (best: tabpfn_v2 -2.3% in 2021-24; ridge_v3 -1.5% in 2026). Always betting the favorite also loses (-2.5% in 2021-24, -1.8% in 2026), because the book's margin sits in the prices. Betting only where the model picks the underdog is negative for all 28 models in both periods (best: tabpfn_v2 -1.4%, range -15% to +14%, 2021-24; ridge_v3 -1.8%, range -22% to +30%, 2026, 42 bets).
- In 2021-24 the favorite beat the model on the disagreement games for 27 of 28 models at the 5% level (simple sign test; tabpfn_v2 p=0.08). In 2026 that holds for 12 of 28; with only 32-53 disagreement games per model the 2026 ranges are wide, so 2026 alone can neither confirm nor rule out a small difference.
- The differences between the models (ridge_v3, xgb, blends, TabPFN, combos) are one to two points of win rate and well inside each other's ranges. Weekly-refit TabPFN, blends and combos do not change the picture.

## How this was done (what is and is not verified)

- Pick = the team the model predicts to win (predicted home margin above 0 -> home, below 0 -> away). Baseline = the favorite by the nflverse closing spread (home favored when spread_line > 0). The moneyline favorite differs from the spread favorite in 6 of 1,139 games (2021-24) and 2 of 193 (2026); both are shown, results are identical to rounding.
- Moneyline prices = nflverse `home_moneyline` / `away_moneyline`. They are **close-like with capture time unknown, not our verified close**, and I did not check them against a second source. Every 2021-24 and finished 2026 game has both prices (no fallback price needed). 1 unit flat per game, win pays the American-odds profit, loss -1, a tied game (3 in 2021-24, 1 in 2026) is a push with no result. Win % excludes ties.
- Periods: 2021-24 pooled = the same 1,139 games as the earlier comparisons; 2026 weeks 1-13 = the 193 finished games. 2025 holdout never read. 95% ranges bootstrap whole season-weeks.
- Predictions: 2021-24 predictions are not stored in the repo, so I regenerated them (walk-forward, same code and fold table as the earlier tables). Check: the rebuilt average margin miss of all 14 regenerated models matches `model_scorecard.csv` to 4 decimals. TabPFN once-a-season comes from the hf_ci branch file, weekly TabPFN from the committed parquets, 2026 from `/mnt/project-files/market-hawk/predictions_2026/`. Blends and combos are equal-weight means of margin predictions, as in earlier tables.
- constant_v1 predicts +2.3 home margin for every game, so it is identical to "always pick home" (54.9% in 2021-24, 52.6% in 2026) and is shown as a baseline, not a model.
- "Break-even" in the table = the average win rate those underdog picks need at their prices to make 0.
- Not tested: anything with a minimum-edge rule or a probability threshold (the picks are every game / every disagreement), and the models' own win probabilities.

## Charts

- Win rate vs the favorite line and the coin-flip band: `winner_su_chart.png`
- Return on all picks: `winner_roi_all_chart.png`
- Return when the model picks the underdog: `winner_roi_disagree_chart.png`

## Tables

Columns: right-wrong = games picked correctly vs not (ties left out); "vs favorite" = win % minus the favorite's; all-picks ROI = 1 unit on every pick at the moneyline; "picks vs favorite" = number of games where the model's pick is not the favorite, and how many of those it won.

## 2021-24 pooled

| model | right-wrong | win % (95% range) | vs favorite | all-picks ROI | picks vs favorite | won of those | break-even | ROI on those (95% range) |
|---|---|---|---|---|---|---|---|---|
| **favorite (moneyline)** | 757-379 | 66.6 (64.0 to 69.3) | +0.0 | -2.5% | 6 | 3-3 (50%) | 52% | -4.7% (too few) |
| **favorite (spread)** | 757-379 | 66.6 (64.0 to 69.3) | +0.0 | -2.5% | 0 | - | - | - |
| tabpfn_v2 | 733-403 | 64.5 (61.9 to 67.1) | -2.1 | -2.3% | 172 | 74-98 (43%) | 44% | -1.4% (-15 to +14) |
| tabpfn_v2_wk | 727-409 | 64.0 (61.4 to 66.5) | -2.6 | -3.5% | 170 | 70-100 (41%) | 45% | -6.4% (-22 to +9) |
| c2 | 726-410 | 63.9 (61.2 to 66.6) | -2.7 | -3.3% | 181 | 75-106 (41%) | 44% | -5.6% (-21 to +10) |
| c4 | 726-410 | 63.9 (61.1 to 66.7) | -2.7 | -3.5% | 180 | 74-105 (41%) | 45% | -6.6% (-23 to +11) |
| xgb_v3_shallow | 726-410 | 63.9 (61.3 to 66.6) | -2.7 | -3.6% | 174 | 71-102 (41%) | 44% | -6.9% (-22 to +9) |
| c2w | 726-410 | 63.9 (61.2 to 66.6) | -2.7 | -3.6% | 173 | 71-102 (41%) | 45% | -6.7% (-23 to +10) |
| c1w | 726-410 | 63.9 (61.2 to 66.8) | -2.7 | -3.6% | 174 | 71-102 (41%) | 45% | -6.8% (-22 to +10) |
| c5 | 725-411 | 63.8 (61.1 to 66.6) | -2.8 | -3.7% | 179 | 73-105 (41%) | 45% | -7.5% (-24 to +9) |
| c3 | 725-411 | 63.8 (61.2 to 66.5) | -2.8 | -3.9% | 170 | 69-101 (41%) | 45% | -7.5% (-23 to +9) |
| xgb_v3_deep | 725-411 | 63.8 (61.1 to 66.6) | -2.8 | -3.4% | 176 | 72-104 (41%) | 44% | -6.5% (-23 to +10) |
| ridge_v3 | 724-412 | 63.7 (60.9 to 66.5) | -2.9 | -3.8% | 184 | 75-108 (41%) | 45% | -7.4% (-21 to +7) |
| ridge_v3_int | 724-412 | 63.7 (61.0 to 66.4) | -2.9 | -3.5% | 188 | 77-110 (41%) | 44% | -6.3% (-21 to +8) |
| ridge_v2 | 724-412 | 63.7 (61.1 to 66.4) | -2.9 | -4.0% | 178 | 72-105 (41%) | 45% | -8.2% (-23 to +8) |
| c3w | 724-412 | 63.7 (61.1 to 66.4) | -2.9 | -4.1% | 172 | 69-102 (40%) | 45% | -8.4% (-24 to +8) |
| bayes_od_v1 | 723-413 | 63.6 (61.1 to 66.1) | -3.0 | -2.8% | 196 | 81-115 (41%) | 43% | -4.4% (-21 to +11) |
| c1 | 723-413 | 63.6 (60.8 to 66.5) | -3.0 | -4.0% | 176 | 71-105 (40%) | 45% | -8.3% (-25 to +9) |
| xgb_v3_huber | 723-413 | 63.6 (60.9 to 66.4) | -3.0 | -3.8% | 187 | 76-110 (41%) | 44% | -7.3% (-23 to +9) |
| blend_rx2 | 722-414 | 63.6 (60.9 to 66.3) | -3.1 | -4.1% | 178 | 71-106 (40%) | 44% | -8.5% (-24 to +7) |
| c6w | 722-414 | 63.6 (60.7 to 66.4) | -3.1 | -4.2% | 176 | 70-105 (40%) | 44% | -9.4% (-25 to +7) |
| c6 | 722-414 | 63.6 (60.7 to 66.5) | -3.1 | -4.2% | 178 | 71-106 (40%) | 45% | -9.3% (-25 to +7) |
| kalman_gs_v1 | 722-414 | 63.6 (60.9 to 66.2) | -3.1 | -3.6% | 187 | 76-111 (41%) | 44% | -6.1% (-21 to +9) |
| xgb_v3 | 720-416 | 63.4 (60.7 to 66.1) | -3.3 | -4.4% | 182 | 72-109 (40%) | 44% | -10.0% (-26 to +6) |
| xgb_v2 | 720-416 | 63.4 (60.8 to 66.2) | -3.3 | -4.2% | 185 | 74-111 (40%) | 44% | -9.2% (-24 to +6) |
| blend_rx3 | 718-418 | 63.2 (60.4 to 66.0) | -3.4 | -4.9% | 178 | 69-108 (39%) | 44% | -11.7% (-27 to +4) |
| xgb_v1 | 713-423 | 62.8 (60.0 to 65.5) | -3.9 | -5.1% | 193 | 74-118 (39%) | 44% | -12.5% (-27 to +1) |
| elo_v1 | 713-423 | 62.8 (60.1 to 65.5) | -3.9 | -4.8% | 198 | 77-121 (39%) | 44% | -11.0% (-25 to +3) |
| ridge_v1 | 711-425 | 62.6 (60.0 to 65.2) | -4.0 | -5.2% | 195 | 74-120 (38%) | 44% | -12.2% (-25 to +1) |
| blend_rxe3 | 707-429 | 62.2 (59.5 to 65.1) | -4.4 | -6.7% | 178 | 64-114 (36%) | 44% | -18.2% (-33 to -3) |
| constant_v1 | 624-512 | 54.9 (52.4 to 57.6) | -11.7 | -3.8% | 441 | 153-286 (35%) | 38% | -4.4% (-17 to +9) |
| **always home** | 624-512 | 54.9 (52.4 to 57.6) | -11.7 | -3.8% | 441 | 153-286 (35%) | 38% | -4.4% (-17 to +9) |

## 2026 weeks 1-13

| model | right-wrong | win % (95% range) | vs favorite | all-picks ROI | picks vs favorite | won of those | break-even | ROI on those (95% range) |
|---|---|---|---|---|---|---|---|---|
| **favorite (moneyline)** | 130-62 | 67.7 (62.1 to 74.0) | +0.0 | -1.8% | 2 | 1-1 (50%) | 53% | -4.5% (too few) |
| **favorite (spread)** | 130-62 | 67.7 (62.6 to 73.7) | +0.0 | -1.8% | 0 | - | - | - |
| elo_v1 | 122-70 | 63.5 (56.9 to 69.7) | -4.2 | -2.9% | 39 | 15-23 (39%) | 42% | -10.2% (-40 to +24) |
| ridge_v3_int | 121-71 | 63.0 (55.9 to 71.5) | -4.7 | -1.5% | 42 | 16-25 (39%) | 41% | -1.8% (-22 to +30) |
| ridge_v3 | 121-71 | 63.0 (55.9 to 71.5) | -4.7 | -1.5% | 42 | 16-25 (39%) | 41% | -1.8% (-22 to +30) |
| c3 | 121-71 | 63.0 (56.5 to 71.2) | -4.7 | -2.1% | 39 | 15-24 (38%) | 41% | -4.1% (-32 to +23) |
| tabpfn_v2_wk | 120-72 | 62.5 (55.7 to 70.2) | -5.2 | -5.9% | 34 | 12-22 (35%) | 42% | -18.9% (-46 to +11) |
| ridge_v2 | 120-72 | 62.5 (55.8 to 70.7) | -5.2 | -1.6% | 45 | 17-27 (39%) | 41% | -2.1% (-18 to +20) |
| c3w | 120-72 | 62.5 (55.7 to 70.7) | -5.2 | -2.8% | 40 | 15-25 (38%) | 40% | -6.5% (-32 to +22) |
| xgb_v1 | 120-72 | 62.5 (54.2 to 70.4) | -5.2 | -3.9% | 38 | 14-24 (37%) | 41% | -9.7% (-53 to +36) |
| tabpfn_v2 | 120-72 | 62.5 (54.7 to 70.9) | -5.2 | -5.7% | 36 | 13-23 (36%) | 43% | -17.4% (-52 to +15) |
| c2 | 118-74 | 61.5 (54.2 to 68.8) | -6.3 | -8.2% | 34 | 11-23 (32%) | 43% | -28.1% (-63 to +2) |
| xgb_v3_huber | 118-74 | 61.5 (53.1 to 69.5) | -6.3 | -8.4% | 34 | 11-23 (32%) | 43% | -29.3% (-64 to +14) |
| kalman_gs_v1 | 118-74 | 61.5 (53.8 to 69.8) | -6.3 | -7.5% | 34 | 11-23 (32%) | 41% | -25.2% (-53 to +8) |
| blend_rxe3 | 118-74 | 61.5 (53.6 to 70.0) | -6.3 | -6.3% | 36 | 12-24 (33%) | 42% | -16.5% (-55 to +22) |
| xgb_v3_shallow | 117-75 | 60.9 (53.3 to 68.2) | -6.8 | -8.4% | 37 | 12-25 (32%) | 42% | -26.4% (-61 to +7) |
| c1w | 117-75 | 60.9 (53.1 to 70.2) | -6.8 | -6.7% | 39 | 13-26 (33%) | 42% | -16.5% (-55 to +19) |
| c6 | 117-75 | 60.9 (52.8 to 69.3) | -6.8 | -6.9% | 39 | 13-26 (33%) | 42% | -17.7% (-60 to +22) |
| c4 | 117-75 | 60.9 (53.2 to 68.4) | -6.8 | -9.2% | 35 | 11-24 (31%) | 43% | -30.2% (-66 to +7) |
| c1 | 117-75 | 60.9 (52.7 to 70.6) | -6.8 | -6.7% | 39 | 13-26 (33%) | 42% | -16.5% (-56 to +22) |
| bayes_od_v1 | 117-75 | 60.9 (52.6 to 69.7) | -6.8 | -8.9% | 35 | 11-24 (31%) | 42% | -30.0% (-64 to +4) |
| xgb_v3 | 116-76 | 60.4 (52.6 to 67.9) | -7.3 | -10.4% | 34 | 10-24 (29%) | 43% | -34.7% (-69 to +5) |
| c5 | 116-76 | 60.4 (52.7 to 68.6) | -7.3 | -8.1% | 38 | 12-26 (32%) | 42% | -21.9% (-61 to +14) |
| c2w | 116-76 | 60.4 (53.1 to 68.1) | -7.3 | -10.0% | 34 | 10-24 (29%) | 42% | -34.1% (-68 to -3) |
| c6w | 116-76 | 60.4 (52.7 to 68.6) | -7.3 | -7.9% | 38 | 12-26 (32%) | 42% | -20.9% (-61 to +16) |
| xgb_v3_deep | 114-78 | 59.4 (51.8 to 66.8) | -8.3 | -9.9% | 38 | 11-27 (29%) | 41% | -27.7% (-68 to +8) |
| ridge_v1 | 114-78 | 59.4 (51.3 to 68.4) | -8.3 | -6.2% | 53 | 18-34 (35%) | 40% | -14.3% (-34 to +12) |
| xgb_v2 | 114-78 | 59.4 (52.3 to 66.5) | -8.3 | -12.9% | 32 | 8-24 (25%) | 43% | -46.2% (-70 to -21) |
| blend_rx3 | 113-79 | 58.9 (52.0 to 67.0) | -8.9 | -10.7% | 39 | 11-28 (28%) | 41% | -29.2% (-60 to -4) |
| blend_rx2 | 112-80 | 58.3 (51.5 to 66.8) | -9.4 | -12.3% | 36 | 9-27 (25%) | 41% | -36.6% (-74 to -6) |
| constant_v1 | 101-91 | 52.6 (43.4 to 62.8) | -15.1 | -9.0% | 79 | 25-54 (32%) | 37% | -15.3% (-54 to +30) |
| **always home** | 101-91 | 52.6 (43.4 to 62.8) | -15.1 | -9.0% | 79 | 25-54 (32%) | 37% | -15.3% (-54 to +30) |
