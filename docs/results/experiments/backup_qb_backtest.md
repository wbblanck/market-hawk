# Backup-QB rating backtest

Generated 2026-11-29 21:20 UTC by `python scripts/experiments/backup_qb_backtest.py`. Runtime 323s. Test seasons 2015-2024, step-3 fold table (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) was not read.

Will asked 2026-11-29 (SEA at SF, Purdy out, Mac Jones starting). Pre-registered before the first scored run:

* Candidate ``ridge_v3_bq`` = ``ridge_v3`` except, when ``qb_out`` = 1, ``qb_epa`` is the backup's own EPA per
  dropback over his last 16 games played (any team) before T, shrunk toward replacement level:
  ``(epa_sum + 200 * -0.15) / (dropbacks + 200)``. Same 16-game window and 200 pseudo-dropbacks as the starter
  rating, so no new constants.
* The backup is the first QB on the point-in-time depth chart (``data.nflverse_depth.qb_depth``: QB1, then QB2)
  who is not the out starter. No chart -> replacement level, as now. Weekly charts (2001-2024) sometimes lag, so
  this is approximate.
* Walk-forward 2015-2024 on the step-3 fold table, paired game bootstrap vs ``ridge_v3`` on all games and on
  games where a starter was out. 2025 (holdout) is never read. Weather inputs are recorded weather for both.

Starter-out game sides seen while fitting and predicting: 260; rated from the backup's own record: 260. Test games with a starter out: 101.

## Pooled accuracy

| model_id | n_games | mae_margin | rmse_margin | bias_margin | mae_total | rmse_total | n_win | logloss_win | brier_win |
|---|---|---|---|---|---|---|---|---|---|
| ridge_v3 | 2743 | 10.1186 | 13.0495 | 0.4498 | 10.6311 | 13.4567 | 2734 | 0.6324 | 0.2211 |
| ridge_v3_bq | 2743 | 10.1300 | 13.0582 | 0.4703 | 10.6335 | 13.4617 | 2734 | 0.6322 | 0.2210 |

## Paired bootstrap (candidate minus ridge_v3; negative = candidate better)

| candidate | baseline | metric | n_games | diff | lo | hi |
|---|---|---|---|---|---|---|
| ridge_v3_bq | ridge_v3 | abs_margin | 2743 | 0.0114 | -0.0014 | 0.0247 |
| ridge_v3_bq | ridge_v3 | abs_margin (games with a starter out) | 101 | -0.0827 | -0.2413 | 0.0633 |
| ridge_v3_bq | ridge_v3 | abs_total | 2743 | 0.0024 | -0.0058 | 0.0105 |
| ridge_v3_bq | ridge_v3 | abs_total (games with a starter out) | 101 | -0.0909 | -0.2044 | 0.0222 |
| ridge_v3_bq | ridge_v3 | logloss_win | 2734 | -0.0002 | -0.0008 | 0.0005 |
| ridge_v3_bq | ridge_v3 | logloss_win (games with a starter out) | 101 | -0.0049 | -0.0120 | 0.0025 |


## Reading

No significant change. On the 101 test games with a starter out the backup's own record leans better (margin -0.08,
total -0.09 points MAE, win log loss -0.005) but every interval includes zero. On all games margin MAE is +0.011
[-0.001, +0.025] worse: refitting moves the qb_epa coefficient for every game. Not adopted; ridge_v3 keeps the
generic -0.15 replacement rating. Caveats: weekly depth charts lag, about 10 starter-out games a season is a small sample.
