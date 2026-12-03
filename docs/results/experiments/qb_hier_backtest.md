# qb_hier_v1: hierarchical QB rating backtest

Experiment `20261202-qb-hier-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section A). Generated 2026-12-02 15:16 UTC by `python scripts/experiments/qb_hier_backtest.py`. Runtime 466s. Test seasons 2015-2024, T = kickoff - 24h. 2025 not read.

Starter-out feature builds (counted per weekly refit, so not unique games): 260; all replaced by the depth-chart backup's posterior.

## Verdict (primary tests)

| target | n | slope_ridge_v3 | slope_qbh | slope_qbh_lo95 | diff_slope_lo95 | p1 | picks_n | hit_rate | p2 | slope_2015_2019 | slope_2020_2024 | holm_threshold | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| margin | 2743 | 0.1189 | 0.1071 | -0.0182 | -0.0420 | 0.0823 | 1547 | 0.5139 | 0.7897 | 0.1534 | 0.0580 | 0.0250 | fail |
| total | 2743 | 0.0764 | 0.0783 | -0.0550 | -0.0285 | 0.1666 | 1533 | 0.5055 | 0.9274 | 0.0072 | 0.1253 | 0.0500 | fail |

P1: slope of (result - line) on (prediction - line); lower bound is the one-sided 95% bootstrap bound (season-week clusters). P2: hit rate vs 52.38% where |prediction - line| >= 1.5. Holm over margin and total. Line = nflverse spread_line / total_line.

## Pooled accuracy

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 2743 | 10.1186 | 13.0495 | 0.4498 | 10.6311 | 13.4567 | 2734 | 0.6324 | 0.2211 |
| ridge_v3_qbh | 2743 | 10.1249 | 13.0519 | 0.4303 | 10.6271 | 13.4592 | 2734 | 0.6317 | 0.2208 |

## Paired bootstrap (candidate minus ridge_v3; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_v3_qbh | ridge_v3 | abs_margin | 2743 | 0.0062 | -0.0180 | 0.0309 |
| ridge_v3_qbh | ridge_v3 | abs_total | 2743 | -0.0040 | -0.0261 | 0.0184 |

## Hyperparameters chosen per fit window

```
{
 "2014": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.27,
  "loss": 0.0858
 },
 "2015": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.283,
  "loss": 0.0847
 },
 "2016": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.282,
  "loss": 0.0833
 },
 "2017": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.28,
  "loss": 0.0829
 },
 "2018": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.27,
  "loss": 0.0828
 },
 "2019": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.276,
  "loss": 0.0826
 },
 "2020": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.284,
  "loss": 0.0821
 },
 "2021": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.285,
  "loss": 0.0817
 },
 "2022": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.28,
  "loss": 0.0809
 },
 "2023": {
  "rho": 0.95,
  "k0": 200.0,
  "beta": 0.282,
  "loss": 0.0805
 }
}
```


**Result: both primary tests fail on both targets, so the pre-registered kill rule applies (player-rating work stops).** The hierarchical rating chose `rho` = 0.95 and `k0` = 200 in every window, i.e. the data re-discovered the hand-set 200 pseudo-dropbacks. MAE is unchanged (margin +0.006, total -0.004, both inside the 95% interval).
