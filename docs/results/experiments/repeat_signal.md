# Repeat-signal test: is there anything for an adaptive model to learn?

Generated 2026-11-30 02:24 UTC by `python scripts/experiments/repeat_signal.py`.
Research only. 2,743 games from 2015-2024 with an nflverse closing spread and total (5,486 team-game rows);
ridge_v3 = walk-forward OOF (T = kickoff - 24h). 2025 (holdout) and 2026 were not read. Pre-registered tests in the
script docstring; Bonferroni over 4 tests (alpha 0.0125); permutation p-values with 2,000 shuffles.

**Verdict:** No primary test passes: there is no week-to-week carry-over for an adaptive model to learn, so the adaptive build stops here.

## Primary tests

`stat` = correlation (P1-P3) or lag-1 autocorrelation (P4); `null_mean` / `null_sd` = its centre and spread under
the shuffle (shuffling inside a season is not centred on 0, so p-values are two-sided around the null mean).
Power: with these sample sizes a true correlation of about 3 x null_sd (~0.04 for P1-P3, ~0.15 for P4) would have
been detected.

| test | what | stat | null_mean | null_sd | p | passes |
|---|---|---|---|---|---|---|
| P1 | market spread errors persist by team (ATS residual vs previous-3 mean) | -0.0118 | -0.0028 | 0.0129 | 0.4880 | False |
| P2 | market total errors persist by team (total residual vs the team's previous-3 mean) | -0.0045 | -0.0118 | 0.0122 | 0.5520 | False |
| P3 | ridge_v3 misses persist by team (error vs previous-3 mean) | -0.0044 | 0.0043 | 0.0123 | 0.4750 | False |
| P4 | ridge_v3 weekly skill vs the close persists (lag-1 autocorrelation) | 0.0119 | -0.0219 | 0.0518 | 0.5275 | False |

## Other windows (descriptive)

Correlation of each team-game value with the mean of the same team's previous k games that season.

| series | window | corr |
|---|---|---|
| market spread error (ATS) | previous 1 | -0.0016 |
| market spread error (ATS) | previous 3 | -0.0118 |
| market spread error (ATS) | previous 6 | 0.0134 |
| market spread error (ATS) | EWMA 0.3 | -0.0134 |
| ridge_v3 error | previous 1 | -0.0022 |
| ridge_v3 error | previous 3 | -0.0044 |
| ridge_v3 error | previous 6 | 0.0247 |
| ridge_v3 error | EWMA 0.3 | -0.0090 |
| market total error (team rows) | previous 1 | 0.0056 |
| market total error (team rows) | previous 3 | -0.0045 |
| market total error (team rows) | previous 6 | -0.0012 |
| market total error (team rows) | EWMA 0.3 | -0.0112 |

## Practical check (descriptive)

close + slope x team's recent ATS residual, slope fit on earlier seasons only. `gain` = MAE of the close minus MAE of the corrected line
(positive = the correction helps). Pooled gain -0.0063 points per game.

| season | n | slope | mae_close | mae_adj | gain |
|---|---|---|---|---|---|
| 2016.0000 | 219.0000 | -0.0324 | 8.9087 | 8.9215 | -0.0128 |
| 2017.0000 | 218.0000 | 0.0084 | 9.7385 | 9.7401 | -0.0016 |
| 2018.0000 | 219.0000 | 0.0122 | 9.9018 | 9.9130 | -0.0112 |
| 2019.0000 | 219.0000 | -0.0159 | 10.2740 | 10.2697 | 0.0042 |
| 2020.0000 | 221.0000 | -0.0164 | 10.1471 | 10.1336 | 0.0134 |
| 2021.0000 | 237.0000 | -0.0295 | 10.7194 | 10.7092 | 0.0103 |
| 2022.0000 | 236.0000 | -0.0407 | 8.7924 | 8.7954 | -0.0031 |
| 2023.0000 | 237.0000 | -0.0348 | 9.8966 | 9.9279 | -0.0313 |
| 2024.0000 | 237.0000 | -0.0306 | 9.4072 | 9.4299 | -0.0227 |
