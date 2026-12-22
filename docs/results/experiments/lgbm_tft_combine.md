# LightGBM and TFT, alone and combined with the tweaked ridge (2026-12-22, research only)

Requested by Will. Plan: addendum in `docs/methodology/preregistration_tweaks.md`. Code: `scripts/experiments/tweaks/` (`tune_lgbm.py`,
`run_trees.py`, `tft.py`, `eval_combine.py`, `chart_combine.py`). 2025 never read.

## Result

- **No version is profitable on spreads or over/unders** in 2021-2024 or 2026 weeks 1-15. LightGBM blends pass nothing.
- **On over/under average miss, `r_tft` passes the pre-registered accuracy rule** (2015-2024: -0.049 [-0.094, -0.007] vs ridge_v3, better in 8 of 10
  seasons, not worse in 2026). `r_lgbm_tft` passes at the edge (-0.046 [-0.096, -0.000], 7 of 10). Neither passes on margin.
- Read that with care: 14 new candidates were scored in this study; the gain over `oa_mkt`, the ridge half of the blend, is not established
  (-0.029 [-0.067, +0.008]); and the blend picks sides no better (50.6% in 2015-2024, 44.8% in 2026).

Names: `oa_mkt` = ridge_v3 + opponent-adjusted EPA + past-lines ratings; `r_lgbm`, `r_tft`, `r_lgbm_tft` = equal-weight blends of it with LightGBM, TFT,
or both; `blend_rx3` = the existing ridge_v3 + xgb_v3 blend.

Settings from 2008-2014: LightGBM (4 leaves, 100 trees, 100 games per leaf); TFT hidden 16, dropout 0.3 (sums of margin and total miss: 21.96 for 8/0.1,
21.95 for 8/0.3, 21.89 for 16/0.1, 21.84 for 16/0.3). The TFT choice sits at the edge of its small grid, so a larger one was not ruled out. TFT is our own
compact version, refit once per season; the others refit weekly.

Bets: 1 unit at -110 on the model's side of the nflverse close, every game. The 2026 rows were
corrected on 2026-12-22 (24 outdoor games in weeks 14-15 first ran without forecast weather); `tweaks_study.md` explains the four spread
picks where ridge_v3 here differs from the picks tracker.

TFT is tracked weekly from the first refresh after 2026-12-22 as `tft_v1` (`scripts/shadow_tft.py`), at Will's request. It is not a picks model.

### 2021-2024, spreads (1139 games, line's average miss 9.785)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 10.146 | - | 0/4 | +0.025 [-0.019, +0.068] | 548-559 (49.5%, ROI -5.5%) |
| blend_rx3 | 10.125 | -0.021 [-0.060, +0.016] | 3/4 | +0.004 [-0.049, +0.055] | 552-555 (49.9%, ROI -4.8%) |
| oa_mkt | 10.120 | -0.025 [-0.068, +0.019] | 3/4 | - | 551-556 (49.8%, ROI -5.0%) |
| lgbm | 10.140 | -0.005 [-0.079, +0.066] | 2/4 | +0.020 [-0.055, +0.091] | 548-559 (49.5%, ROI -5.5%) |
| tft | 10.145 | -0.000 [-0.088, +0.086] | 2/4 | +0.025 [-0.061, +0.118] | 551-556 (49.8%, ROI -5.0%) |
| r_lgbm | 10.117 | -0.029 [-0.075, +0.022] | 2/4 | -0.004 [-0.043, +0.035] | 550-557 (49.7%, ROI -5.1%) |
| r_tft | 10.111 | -0.034 [-0.088, +0.019] | 2/4 | -0.009 [-0.052, +0.037] | 548-559 (49.5%, ROI -5.5%) |
| r_lgbm_tft | 10.108 | -0.038 [-0.092, +0.015] | 2/4 | -0.013 [-0.061, +0.036] | 545-562 (49.2%, ROI -6.0%) |

### 2021-2024, over/unders (1139 games, line's average miss 10.285)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 10.435 | - | 0/4 | +0.010 [-0.024, +0.044] | 565-561 (50.2%, ROI -4.2%) |
| blend_rx3 | 10.413 | -0.022 [-0.064, +0.021] | 2/4 | -0.012 [-0.058, +0.034] | 580-546 (51.5%, ROI -1.7%) |
| oa_mkt | 10.425 | -0.010 [-0.044, +0.024] | 2/4 | - | 566-560 (50.3%, ROI -4.0%) |
| lgbm | 10.442 | +0.007 [-0.081, +0.099] | 2/4 | +0.017 [-0.062, +0.095] | 584-542 (51.9%, ROI -1.0%) |
| tft | 10.388 | -0.047 [-0.167, +0.076] | 3/4 | -0.037 [-0.150, +0.083] | 588-538 (52.2%, ROI -0.3%) |
| r_lgbm | 10.413 | -0.022 [-0.080, +0.034] | 2/4 | -0.012 [-0.054, +0.029] | 578-548 (51.3%, ROI -2.0%) |
| r_tft | 10.371 | -0.064 [-0.132, +0.004] | 3/4 | -0.054 [-0.111, +0.005] | 583-543 (51.8%, ROI -1.2%) |
| r_lgbm_tft | 10.383 | -0.052 [-0.122, +0.014] | 3/4 | -0.042 [-0.100, +0.014] | 585-541 (52.0%, ROI -0.8%) |

### 2015-2024, spreads (2743 games, line's average miss 9.821)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 10.116 | - | 0/10 | +0.026 [-0.002, +0.053] | 1354-1315 (50.7%, ROI -3.2%) |
| blend_rx3 | 10.110 | -0.006 [-0.032, +0.021] | 5/10 | +0.020 [-0.020, +0.058] | 1363-1306 (51.1%, ROI -2.5%) |
| oa_mkt | 10.090 | -0.026 [-0.053, +0.002] | 8/10 | - | 1356-1313 (50.8%, ROI -3.0%) |
| lgbm | 10.148 | +0.033 [-0.024, +0.084] | 3/10 | +0.059 [-0.003, +0.117] | 1335-1334 (50.0%, ROI -4.5%) |
| tft | 10.167 | +0.051 [-0.016, +0.116] | 3/10 | +0.077 [+0.006, +0.147] | 1346-1323 (50.4%, ROI -3.7%) |
| r_lgbm | 10.097 | -0.018 [-0.050, +0.011] | 6/10 | +0.007 [-0.025, +0.037] | 1330-1339 (49.8%, ROI -4.9%) |
| r_tft | 10.092 | -0.023 [-0.060, +0.013] | 5/10 | +0.002 [-0.034, +0.037] | 1340-1329 (50.2%, ROI -4.2%) |
| r_lgbm_tft | 10.095 | -0.020 [-0.057, +0.015] | 5/10 | +0.005 [-0.034, +0.045] | 1336-1333 (50.1%, ROI -4.4%) |

### 2015-2024, over/unders (2743 games, line's average miss 10.444)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 10.629 | - | 0/10 | +0.020 [-0.003, +0.045] | 1365-1350 (50.3%, ROI -4.0%) |
| blend_rx3 | 10.604 | -0.025 [-0.057, +0.006] | 6/10 | -0.005 [-0.043, +0.032] | 1377-1338 (50.7%, ROI -3.2%) |
| oa_mkt | 10.609 | -0.020 [-0.045, +0.003] | 6/10 | - | 1357-1358 (50.0%, ROI -4.6%) |
| lgbm | 10.632 | +0.003 [-0.064, +0.068] | 5/10 | +0.023 [-0.042, +0.089] | 1387-1328 (51.1%, ROI -2.5%) |
| tft | 10.621 | -0.008 [-0.088, +0.066] | 7/10 | +0.012 [-0.064, +0.087] | 1383-1332 (50.9%, ROI -2.8%) |
| r_lgbm | 10.594 | -0.035 [-0.074, +0.004] | 6/10 | -0.015 [-0.049, +0.018] | 1372-1343 (50.5%, ROI -3.5%) |
| r_tft | 10.580 | -0.049 [-0.094, -0.007] | 8/10 | -0.029 [-0.067, +0.008] | 1373-1342 (50.6%, ROI -3.5%) |
| r_lgbm_tft | 10.583 | -0.046 [-0.096, -0.000] | 7/10 | -0.026 [-0.068, +0.016] | 1377-1338 (50.7%, ROI -3.2%) |

### 2026 weeks 1-15, spreads (223 games, line's average miss 9.325)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 9.835 | - | 0/1 | -0.002 [-0.075, +0.071] | 110-106 (50.9%, ROI -2.8%) |
| blend_rx3 | 9.821 | -0.014 [-0.291, +0.255] | 1/1 | -0.016 [-0.314, +0.278] | 109-107 (50.5%, ROI -3.7%) |
| oa_mkt | 9.837 | +0.002 [-0.071, +0.075] | 0/1 | - | 107-109 (49.5%, ROI -5.4%) |
| lgbm | 9.944 | +0.109 [-0.361, +0.595] | 0/1 | +0.107 [-0.380, +0.620] | 104-112 (48.1%, ROI -8.1%) |
| tft | 9.785 | -0.050 [-0.380, +0.287] | 1/1 | -0.052 [-0.402, +0.300] | 104-112 (48.1%, ROI -8.1%) |
| r_lgbm | 9.807 | -0.028 [-0.291, +0.237] | 1/1 | -0.030 [-0.303, +0.236] | 106-110 (49.1%, ROI -6.3%) |
| r_tft | 9.710 | -0.125 [-0.327, +0.070] | 1/1 | -0.127 [-0.336, +0.081] | 107-109 (49.5%, ROI -5.4%) |
| r_lgbm_tft | 9.748 | -0.087 [-0.388, +0.211] | 1/1 | -0.089 [-0.400, +0.224] | 108-108 (50.0%, ROI -4.5%) |

### 2026 weeks 1-15, over/unders (223 games, line's average miss 10.406)

| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |
|---|---|---|---|---|---|
| ridge_v3 | 11.192 | - | 0/1 | +0.009 [-0.049, +0.070] | 103-120 (46.2%, ROI -11.8%) |
| blend_rx3 | 11.098 | -0.094 [-0.229, +0.025] | 1/1 | -0.085 [-0.215, +0.036] | 101-122 (45.3%, ROI -13.5%) |
| oa_mkt | 11.183 | -0.009 [-0.070, +0.049] | 1/1 | - | 104-119 (46.6%, ROI -11.0%) |
| lgbm | 11.149 | -0.043 [-0.292, +0.179] | 1/1 | -0.034 [-0.245, +0.154] | 105-118 (47.1%, ROI -10.1%) |
| tft | 10.999 | -0.193 [-0.576, +0.118] | 1/1 | -0.184 [-0.533, +0.102] | 102-121 (45.7%, ROI -12.7%) |
| r_lgbm | 11.130 | -0.062 [-0.237, +0.094] | 1/1 | -0.053 [-0.202, +0.071] | 101-122 (45.3%, ROI -13.5%) |
| r_tft | 11.059 | -0.133 [-0.359, +0.050] | 1/1 | -0.124 [-0.317, +0.037] | 100-123 (44.8%, ROI -14.4%) |
| r_lgbm_tft | 11.082 | -0.109 [-0.338, +0.080] | 1/1 | -0.100 [-0.294, +0.061] | 102-121 (45.7%, ROI -12.7%) |
