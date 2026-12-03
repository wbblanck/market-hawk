# TabPFN on top of ridge_v3

Experiment `20261202-tabpfn-stack-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section D). Base ridge = `ridge_v3` fit on all earlier games (the all-history reference); `tabpfn_stack` adds the ridge's out-of-fold prediction as a feature, `tabpfn_resid` fits the ridge's errors. TabPFN v2, 8-season window, 4 estimators, seed 20261202, test seasons 2015-2024, line = nflverse spread_line / total_line, one-sided 95% bounds, season-week cluster bootstrap with 10000 draws, Holm over the four variant-target tests. 2025 not read.

## Beyond the line (primary)

| variant | target | n | slope | slope_lo95 | p1 | picks | hit | p2 | slope_ridge | diff_slope_lo95 | slope_2015_2019 | slope_2020_2024 | holm_significant | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabpfn_stack | margin | 2743 | 0.0760 | -0.0583 | 0.1804 | 1537 | 0.5062 | 0.9205 | 0.1157 | -0.1012 | 0.1112 | 0.0541 | False | False |
| tabpfn_resid | margin | 2743 | 0.1087 | -0.0186 | 0.0824 | 1556 | 0.5090 | 0.8838 | 0.1157 | -0.0249 | 0.1323 | 0.0884 | False | False |
| tabpfn_stack | total | 2743 | 0.0783 | -0.0529 | 0.1602 | 1620 | 0.5111 | 0.8526 | 0.0132 | -0.0002 | 0.0277 | 0.0923 | False | False |
| tabpfn_resid | total | 2743 | 0.0391 | -0.0820 | 0.3020 | 1614 | 0.5025 | 0.9590 | 0.0132 | -0.0132 | 0.0231 | 0.0272 | False | False |

## MAE against the base ridge (secondary; negative = variant better)

| variant | target | MAE variant | MAE base ridge | difference | 95% CI |
|---|---|---|---|---|---|
| tabpfn_stack | margin | 10.132 | 10.140 | -0.008 | [-0.060, 0.045] |
| tabpfn_resid | margin | 10.133 | 10.140 | -0.007 | [-0.025, 0.011] |
| tabpfn_stack | total | 10.649 | 10.688 | -0.039 | [-0.087, 0.011] |
| tabpfn_resid | total | 10.686 | 10.688 | -0.002 | [-0.032, 0.028] |

Verdict: no variant-target passes; kill rule applies.

