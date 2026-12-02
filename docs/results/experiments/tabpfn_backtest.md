# TabPFN v2 against ridge_v3

Experiment `20261202-tabpfn-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section B). Generated 2026-12-02 23:05 UTC by `scripts/experiments/tabpfn_backtest.py` in GitHub Actions. `tabpfn==10.3.0`, v2 weights, CPU, seed 20261202. Test seasons 2015-2024, one fit per season (training window: 8 seasons, n_estimators 4), T = kickoff - 24h, ridge_v3 features, no line feature. 2025 not read. Runtime 10677s.

As-of feature check: 0 mismatches in 12 sampled rows.

## MAE (paired bootstrap on games; negative difference = TabPFN better)

| target | games | ridge_v3 (window control) | TabPFN v2 | difference | 95% CI | one-sided 95% upper | ridge_v3 all history (reference) |
|---|---|---|---|---|---|---|---|
| margin | 2743 | 10.210 | 10.136 | -0.074 | [-0.144, -0.005] | -0.016 | 10.140 |
| total | 2743 | 10.816 | 10.617 | -0.198 | [-0.272, -0.125] | -0.137 | 10.688 |

## Distribution quality, 2018-2024 (mean -log pmf of the integer outcome, lower is better)

| target | TabPFN native | production (ridge_v3 + k1/t) | TabPFN 80% interval coverage | TabPFN Brier P(y > line) |
|---|---|---|---|---|
| margin | 3.9195 | 3.8843 | 0.7606 | 0.2593 |
| total | 4.0110 | 4.0391 | 0.7884 | 0.2550 |

## Pass rule (per target)

| target | gain >= 0.05 and upper95 < 0 | -log pmf no worse than production | 97.5% upper bound (Holm) | verdict |
|---|---|---|---|---|
| margin | True | False | -0.005 | **fail** |
| total | True | True | -0.125 | **pass** |

Seconds in TabPFN per season: {"2015": 1074, "2016": 1071, "2017": 1052, "2018": 1050, "2019": 1051, "2020": 1050, "2021": 1062, "2022": 1069, "2023": 1085, "2024": 1098}

