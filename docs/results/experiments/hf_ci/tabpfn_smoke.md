# TabPFN v2 against ridge_v3

Experiment `20261202-tabpfn-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section B). Generated 2026-12-02 16:40 UTC by `scripts/experiments/tabpfn_backtest.py` in GitHub Actions. `tabpfn==10.3.0`, v2 weights, CPU, seed 20261202. Test seasons 2024-2024, one fit per season (training window: 8 seasons, n_estimators 4), T = kickoff - 24h, ridge_v3 features, no line feature. 2025 not read. Runtime 1120s.

As-of feature check: 0 mismatches in 12 sampled rows.

## MAE (paired bootstrap on games; negative difference = TabPFN better)

| target | games | ridge_v3 (window control) | TabPFN v2 | difference | 95% CI | one-sided 95% upper | ridge_v3 all history (reference) |
|---|---|---|---|---|---|---|---|
| margin | 285 | 10.126 | 10.012 | -0.113 | [-0.275, 0.037] | 0.022 | 10.084 |
| total | 285 | 9.889 | 9.871 | -0.018 | [-0.134, 0.094] | 0.080 | 9.916 |

## Distribution quality, 2018-2024 (mean -log pmf of the integer outcome, lower is better)

| target | TabPFN native | production (ridge_v3 + k1/t) | TabPFN 80% interval coverage | TabPFN Brier P(y > line) |
|---|---|---|---|---|
| margin | 3.9136 | - | 0.7649 | 0.1407 |
| total | 3.9489 | - | 0.8175 | 0.2541 |

## Pass rule (per target)

| target | gain >= 0.05 and upper95 < 0 | -log pmf no worse than production | 97.5% upper bound (Holm) | verdict |
|---|---|---|---|---|
| margin | False | False | 0.037 | **fail** |
| total | False | False | 0.094 | **fail** |

Seconds in TabPFN per season: {"2024": 1112}

