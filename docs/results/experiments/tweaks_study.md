# Model tweaks study (2026-12-22, research only, nothing adopted)

Will asked whether any model could be tweaked to beat everything we have now. Plan, tuning rule and pass rule were
written before scoring: `docs/methodology/preregistration_tweaks.md`. Code: `scripts/experiments/tweaks/`.
Bench: one cached point-in-time feature table with the production weekly walk-forward rule; it reproduces ridge_v3
(margin MAE 10.116 vs 10.119, total 10.629 vs 10.631). 2025 never read. Tuning seasons 2008-2014, test 2015-2024
(2,743 games), 2026 weeks 1-15 forward (223 games, test rows use the archived day-ahead forecast weather).
Bets: 1 unit at -110 on the model's side of the nflverse close, no minimum edge, pushes refunded.

## Result

**No tweak passes the pre-registered rule** (95% interval below zero on average miss, better in 7 of 10 seasons,
not worse in 2026). Nine new candidates were tried (plus two references, xgb_v3_huber and blend_rx) and two tuning grids, so a lone small pass would have been
discounted anyway. The best ones (`oa_mkt` on margin, the ridge + XGBoost blends on totals) shave about 0.03 points off the average miss, against a gap to the closing line of
0.295 (margin) and 0.185 (total). No tweak's win rate is distinguishable from a coin flip.

Candidates: `oa` opponent-adjusted EPA ratings (half-life 16 weeks, penalty 300, tuned on 2008-14); `mkt` ratings built
from the closing lines of past games only (16 weeks, penalty 20, tuned on 2008-14); `oa_mkt` both; `bias2` add the last
two seasons' average error; `win10` train on the last 10 seasons; `w6` recency-weighted rows; `wins` clip training scores
at the 1st/99th percentile; `xgb_v3_huber` and `xgb_huber_oa` (run on xgboost
3.4.1, which reproduces the published 10.132 / 10.612; see the version note below); `blend_rx` ridge_v3 + xgb_v3_huber; `blend_oa` ridge `oa` + `xgb_huber_oa`.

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
| xgb_v3_huber | 10.132 | +0.016 [-0.037, +0.067] | 4/10 | 10.613 | -0.016 [-0.084, +0.050] | 8/10 | 1344-1325 (50.4%, ROI -3.9%) | 1393-1322 (51.3%, ROI -2.0%) |
| xgb_huber_oa | 10.136 | +0.020 [-0.032, +0.071] | 4/10 | 10.633 | +0.004 [-0.065, +0.072] | 7/10 | 1350-1319 (50.6%, ROI -3.4%) | 1370-1345 (50.5%, ROI -3.7%) |
| blend_rx | 10.104 | -0.012 [-0.039, +0.014] | 5/10 | 10.596 | -0.033 [-0.068, +0.002] | 8/10 | 1356-1313 (50.8%, ROI -3.0%) | 1376-1339 (50.7%, ROI -3.2%) |
| blend_oa | 10.097 | -0.019 [-0.049, +0.010] | 6/10 | 10.597 | -0.032 [-0.069, +0.005] | 7/10 | 1356-1313 (50.8%, ROI -3.0%) | 1386-1329 (51.0%, ROI -2.5%) |

### 2026 weeks 1-15 forward (223 games)

| candidate | margin MAE | vs ridge_v3 [95%] | seasons better | total MAE | vs ridge_v3 [95%] | seasons better | spreads W-L (win%, ROI) | totals W-L (win%, ROI) |
|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 9.835 | - | - | 11.192 | - | - | 110-106 (50.9%, ROI -2.8%) | 103-120 (46.2%, ROI -11.8%) |
| oa | 9.820 | -0.015 | - | 11.180 | -0.011 | - | 108-108 (50.0%, ROI -4.5%) | 105-118 (47.1%, ROI -10.1%) |
| mkt | 9.832 | -0.003 | - | 11.188 | -0.003 | - | 109-107 (50.5%, ROI -3.7%) | 104-119 (46.6%, ROI -11.0%) |
| oa_mkt | 9.837 | +0.002 | - | 11.183 | -0.009 | - | 107-109 (49.5%, ROI -5.4%) | 104-119 (46.6%, ROI -11.0%) |
| bias2 | 9.836 | +0.002 | - | 11.224 | +0.032 | - | 109-107 (50.5%, ROI -3.7%) | 109-114 (48.9%, ROI -6.7%) |
| win10 | 9.757 | -0.078 | - | 11.268 | +0.076 | - | 104-112 (48.1%, ROI -8.1%) | 106-117 (47.5%, ROI -9.3%) |
| w6 | 9.806 | -0.029 | - | 11.142 | -0.050 | - | 103-113 (47.7%, ROI -9.0%) | 110-113 (49.3%, ROI -5.8%) |
| wins | 9.826 | -0.009 | - | 11.182 | -0.010 | - | 109-107 (50.5%, ROI -3.7%) | 101-122 (45.3%, ROI -13.5%) |
| xgb_v3_huber | 9.908 | +0.073 | - | 11.125 | -0.066 | - | 105-111 (48.6%, ROI -7.2%) | 97-126 (43.5%, ROI -17.0%) |
| xgb_huber_oa | 9.907 | +0.072 | - | 11.121 | -0.071 | - | 105-111 (48.6%, ROI -7.2%) | 99-124 (44.4%, ROI -15.2%) |
| blend_rx | 9.798 | -0.036 | - | 11.117 | -0.075 | - | 105-111 (48.6%, ROI -7.2%) | 100-123 (44.8%, ROI -14.4%) |
| blend_oa | 9.782 | -0.053 | - | 11.107 | -0.085 | - | 108-108 (50.0%, ROI -4.5%) | 99-124 (44.4%, ROI -15.2%) |

## Does a bigger disagreement with the line win more? (exploratory, 2015-2024, `edge_split.py`)

Spreads: ridge_v3 wins 49.7% when it is within 1 point of the line, 49.5% at 1-2, 52.2% at 2-3 and 51.8% at 3 or more.
`oa_mkt` at 3 or more points: 399-357 (52.8%, ROI +0.8%, n = 756, 95% range about 49-56%). Totals show no pattern
(ridge_v3 48.2%, 53.1%, 48.9%, 50.7% by the same bins). "All three models agree" picks: spreads 51.0% vs 50.0% when they
do not, totals 50.6% vs 49.4%. None of these is outside the coin-flip band after allowing for the number of cuts.

## What this does and does not say

- Tweaks to training window, weighting, loss, bias, and adding two new kinds of rating each move accuracy by hundredths
  of a point. The new ratings (`oa`, `mkt`) give small gains (together better in 8 of 10 seasons on margin, 6 of 10 on
  totals), not enough to matter against the close.
- **XGBoost version.** The first run of this study used xgboost 3.5.0 (released 2026-12-21), which changes pseudo-Huber results:
  total MAE for xgb_v3_huber is 10.649 on 3.5.0 and 10.613 on 3.4.1 with identical code and data (production code gives the same
  10.650 on 3.5.0). Over 6 seeds with season refits the gap is 10.672 vs 10.654. Squared-error models (xgb_v3, blend_rx3) are
  identical on both versions in that check. `pyproject.toml` now stays below 3.5, and the 3.5.0 version is tracked as its own model (`xgb_version_check.md`).
- Not tested here (so no claim): travel and time-zone distance, referee crews, Next Gen Stats / FTN charting (only recent
  seasons), preseason win-total priors, line-movement features (needs forward capture).
- Bench caveats: 2026 is graded against the nflverse close, not our saved DraftKings lines. ridge_v3 goes 110-106 on spreads here and
  114-102 in the picks tracker on the same games. Four picks flip: two in week 12, where the published backfill cut its history before
  week 11's results were released (a Wednesday game moved the week's cutoff), and two in weeks 14-15, where the Dec 16 save ran before
  week 14's results counted.
- **Correction, 2026-12-22.** The first version of the 2026 table had no forecast weather for 24 outdoor games in weeks 14-15. They were
  added and every 2026 row was rerun. 2015-2024 is unchanged, and no conclusion changed.
