# Model tweaks study (2026-12-22, research only, nothing adopted)

Will asked whether any model could be tweaked to beat everything we have now. Plan, tuning rule and pass rule were
written before scoring: `docs/methodology/preregistration_tweaks.md`. Code: `scripts/experiments/tweaks/`.
Bench: one cached point-in-time feature table with the production weekly walk-forward rule; it reproduces ridge_v3
(margin MAE 10.116 vs 10.119, total 10.629 vs 10.631). 2025 never read. Tuning seasons 2008-2014, test 2015-2024
(2,743 games), 2026 weeks 1-15 forward (223 games, test rows use the archived day-ahead forecast weather).
Bets: 1 unit at -110 on the model's side of the nflverse close, no minimum edge, pushes refunded.

## Result

**No tweak passes the pre-registered rule** (95% interval below zero on average miss, better in 7 of 10 seasons,
not worse in 2026). Twelve candidates were tried plus two tuning grids, so a lone small pass would have been
discounted anyway. The best ones shave 0.01-0.03 points off the average miss, against a gap to the closing line of
0.295 (margin) and 0.185 (total). No tweak's win rate is distinguishable from a coin flip.

Candidates: `oa` opponent-adjusted EPA ratings (half-life 16 weeks, penalty 300, tuned on 2008-14); `mkt` ratings built
from the closing lines of past games only (16 weeks, penalty 20, tuned on 2008-14); `oa_mkt` both; `bias2` add the last
two seasons' average error; `win10` train on the last 10 seasons; `w6` recency-weighted rows; `wins` clip training scores
at the 1st/99th percentile; `xgb_v3_huber` and `xgb_huber_oa` (XGBoost rebuilt on this bench, about 0.04 worse on total MAE than the
production copy, so treat as approximate); `blend_rx` ridge_v3 + xgb_v3_huber; `blend_oa` ridge `oa` + `xgb_huber_oa`.

### Test seasons 2015-2024 (2,743 games)

| candidate | margin MAE | vs ridge_v3 [95%] | seasons better | total MAE | vs ridge_v3 [95%] | seasons better | spreads W-L (win%, ROI) | totals W-L (win%, ROI) |
|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 10.116 | - | - | 10.629 | - | - | 1354-1315 (50.7%, ROI -3.2%) | 1365-1350 (50.3%, ROI -4.0%) |
| oa | 10.102 | -0.014 [-0.028, +0.001] | 7/10 | 10.615 | -0.014 [-0.030, +0.002] | 7/10 | 1362-1307 (51.0%, ROI -2.6%) | 1368-1347 (50.4%, ROI -3.8%) |
| mkt | 10.100 | -0.015 [-0.040, +0.008] | 6/10 | 10.607 | -0.022 [-0.041, -0.003] | 5/10 | 1367-1302 (51.2%, ROI -2.2%) | 1372-1343 (50.5%, ROI -3.5%) |
| oa_mkt | 10.090 | -0.026 [-0.053, +0.002] | 8/10 | 10.609 | -0.020 [-0.045, +0.003] | 6/10 | 1356-1313 (50.8%, ROI -3.0%) | 1357-1358 (50.0%, ROI -4.6%) |
| bias2 | 10.104 | -0.011 [-0.042, +0.020] | 6/10 | 10.634 | +0.005 [-0.015, +0.026] | 4/10 | 1368-1301 (51.3%, ROI -2.1%) | 1352-1363 (49.8%, ROI -4.9%) |
| win10 | 10.143 | +0.028 [-0.011, +0.067] | 3/10 | 10.649 | +0.020 [-0.028, +0.068] | 7/10 | 1371-1298 (51.4%, ROI -1.9%) | 1364-1351 (50.2%, ROI -4.1%) |
| w6 | 10.139 | +0.023 [-0.008, +0.055] | 2/10 | 10.646 | +0.017 [-0.022, +0.056] | 6/10 | 1347-1322 (50.5%, ROI -3.7%) | 1367-1348 (50.3%, ROI -3.9%) |
| wins | 10.127 | +0.011 [-0.008, +0.032] | 6/10 | 10.626 | -0.003 [-0.007, +0.001] | 6/10 | 1344-1325 (50.4%, ROI -3.9%) | 1368-1347 (50.4%, ROI -3.8%) |
| xgb_v3_huber | 10.146 | +0.031 [-0.024, +0.082] | 4/10 | 10.649 | +0.020 [-0.055, +0.096] | 5/10 | 1346-1323 (50.4%, ROI -3.7%) | 1390-1325 (51.2%, ROI -2.3%) |
| xgb_huber_oa | 10.149 | +0.034 [-0.020, +0.084] | 4/10 | 10.651 | +0.023 [-0.053, +0.095] | 5/10 | 1347-1322 (50.5%, ROI -3.7%) | 1398-1317 (51.5%, ROI -1.7%) |
| blend_rx | 10.109 | -0.006 [-0.034, +0.020] | 6/10 | 10.610 | -0.019 [-0.057, +0.019] | 7/10 | 1340-1329 (50.2%, ROI -4.2%) | 1384-1331 (51.0%, ROI -2.7%) |
| blend_oa | 10.102 | -0.014 [-0.042, +0.013] | 6/10 | 10.602 | -0.027 [-0.066, +0.011] | 7/10 | 1345-1324 (50.4%, ROI -3.8%) | 1389-1326 (51.2%, ROI -2.3%) |

### 2026 weeks 1-15 forward (223 games)

| candidate | margin MAE | vs ridge_v3 [95%] | seasons better | total MAE | vs ridge_v3 [95%] | seasons better | spreads W-L (win%, ROI) | totals W-L (win%, ROI) |
|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 9.801 | - | - | 11.162 | - | - | 109-107 (50.5%, ROI -3.7%) | 103-120 (46.2%, ROI -11.8%) |
| oa | 9.785 | -0.015 | - | 11.151 | -0.012 | - | 108-108 (50.0%, ROI -4.5%) | 105-118 (47.1%, ROI -10.1%) |
| mkt | 9.791 | -0.010 | - | 11.159 | -0.003 | - | 109-107 (50.5%, ROI -3.7%) | 106-117 (47.5%, ROI -9.3%) |
| oa_mkt | 9.797 | -0.004 | - | 11.153 | -0.009 | - | 107-109 (49.5%, ROI -5.4%) | 106-117 (47.5%, ROI -9.3%) |
| bias2 | 9.812 | +0.011 | - | 11.194 | +0.032 | - | 109-107 (50.5%, ROI -3.7%) | 110-113 (49.3%, ROI -5.8%) |
| win10 | 9.743 | -0.058 | - | 11.243 | +0.081 | - | 103-113 (47.7%, ROI -9.0%) | 106-117 (47.5%, ROI -9.3%) |
| w6 | 9.784 | -0.016 | - | 11.096 | -0.067 | - | 101-115 (46.8%, ROI -10.7%) | 110-113 (49.3%, ROI -5.8%) |
| wins | 9.792 | -0.008 | - | 11.153 | -0.009 | - | 108-108 (50.0%, ROI -4.5%) | 101-122 (45.3%, ROI -13.5%) |
| xgb_v3_huber | 9.966 | +0.165 | - | 11.179 | +0.017 | - | 104-112 (48.1%, ROI -8.1%) | 99-124 (44.4%, ROI -15.2%) |
| xgb_huber_oa | 9.916 | +0.115 | - | 11.184 | +0.022 | - | 104-112 (48.1%, ROI -8.1%) | 104-119 (46.6%, ROI -11.0%) |
| blend_rx | 9.800 | -0.000 | - | 11.128 | -0.034 | - | 105-111 (48.6%, ROI -7.2%) | 103-120 (46.2%, ROI -11.8%) |
| blend_oa | 9.760 | -0.040 | - | 11.123 | -0.039 | - | 110-106 (50.9%, ROI -2.8%) | 102-121 (45.7%, ROI -12.7%) |

## Does a bigger disagreement with the line win more? (exploratory, 2015-2024, `edge_split.py`)

Spreads: ridge_v3 wins 49.7% when it is within 1 point of the line, 49.5% at 1-2, 52.2% at 2-3 and 51.8% at 3 or more.
`oa_mkt` at 3 or more points: 399-357 (52.8%, ROI +0.8%, n = 756, 95% range about 49-56%). Totals show no pattern
(ridge_v3 48.2%, 53.1%, 48.9%, 50.7% by the same bins). "All three models agree" picks: spreads 50.8% vs 50.5% when they
do not, totals 51.1% vs 47.9%. None of these is outside the coin-flip band after allowing for the number of cuts.

## What this does and does not say

- Tweaks to training window, weighting, loss, bias, and adding two new kinds of rating each move accuracy by hundredths
  of a point. The new ratings (`oa`, `mkt`) are the only consistent small gains (7-8 of 10 seasons on margin) and are
  not enough to matter against the close.
- Not tested here (so no claim): travel and time-zone distance, referee crews, Next Gen Stats / FTN charting (only recent
  seasons), preseason win-total priors, line-movement features (needs forward capture).
- Bench caveats: 2026 is graded against the nflverse close, not our saved DraftKings lines; archived forecast weather
  exists for 123 of the outdoor 2026 games.
