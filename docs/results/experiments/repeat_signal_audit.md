# Audit of the repeat-signal test

Generated 2026-11-30 05:21 UTC by `python scripts/experiments/repeat_signal_audit.py`.
Research only. Audits `repeat_signal.md` (PR #20). 2,743 games / 5,486 team-game rows from 2015-2024 (nflverse);
replication on AusSportsBetting closes. 2025 (holdout) and 2026 were not read. Pre-registration and reading list
in the script docstring.

**Verdict:** No check finds a carry-over. 'Nothing to adapt to' holds as far as these tests can see: the test would have caught a just-bettable carry-over about 82% of the time, and carry-overs it would miss are too small to beat -110.

## B. Independent re-implementation

Raw nflverse CSV, raw team codes, pandas shift/rolling; no code shared with the original.

| test | published | reimplemented | match |
|---|---|---|---|
| P1 | -0.0118 | -0.0118 | yes |
| P2 | -0.0045 | -0.0045 | yes |
| P3 | -0.0044 | -0.0044 | yes |

## A. Power: would a real carry-over have been caught?

A planted team-season AR(1) mispricing (phi 0.8) of the given SD is added to shuffled real residuals; 200 runs each.
`detected_pct` = share of runs where P1 flags it; `top20_win_pct` = ATS win rate betting the previous-3 side on the
20% of games with the biggest previous-3 mean (break-even at -110: 52.38%).

| planted_sd_pts | mean_corr | detected_pct | top20_win_pct | bettable |
|---|---|---|---|---|
| 0.00 | -0.00 | 1.00 | 48.93 | no |
| 0.50 | -0.00 | 2.00 | 49.18 | no |
| 1.00 | 0.01 | 5.00 | 50.07 | no |
| 1.50 | 0.01 | 14.50 | 50.75 | no |
| 2.00 | 0.02 | 39.00 | 51.55 | no |
| 2.50 | 0.04 | 81.50 | 52.85 | yes |
| 3.00 | 0.05 | 96.00 | 53.63 | yes |
| 4.00 | 0.09 | 100.00 | 56.62 | yes |

80% detection from a planted SD of 2.5 points; first bettable size 2.5 points (detected in 82% of runs).

## C. Opponent-adjusted carry-over (ridge team ATS ratings, season to date)

| lambda | corr | null_mean | null_sd | p |
|---|---|---|---|---|
| 5.0000 | -0.0138 | -0.0003 | 0.0196 | 0.4780 |
| 2.0000 | -0.0211 | nan | nan | nan |
| 10.0000 | -0.0089 | nan | nan | nan |
| 20.0000 | -0.0053 | nan | nan | nan |

## D. State-space drift by maximum likelihood (local-level model per team-season)

SDs in points. `predictable_sd_after_8` = how much of a team's next ATS result its own first 8 games could
predict under the fitted model. LR halved for the two rows per game; p from the chi-bar-squared boundary mix.

| series | noise_sd | season_level_sd | weekly_drift_sd | predictable_sd_after_8 | LR | p |
|---|---|---|---|---|---|---|
| market spread error (ATS) | 12.769 | 0.000 | 0.000 | 0.000 | 0.000 | 0.750 |
| ridge_v3 error | 13.029 | 0.739 | 0.000 | 0.117 | 0.231 | 0.538 |
| market total error | 13.217 | 0.000 | 0.150 | 0.020 | 0.016 | 0.698 |

## E. Where carry-over could hide (Holm across 5)

| split | n | corr | null_mean | null_sd | p | p_holm | passes |
|---|---|---|---|---|---|---|---|
| weeks 2-6, last 3 games across seasons | 1458 | -0.0024 | 0.0012 | 0.0268 | 0.8990 | 1.0000 | False |
| weeks 7+ | 3640 | -0.0110 | -0.0024 | 0.0142 | 0.5575 | 1.0000 | False |
| 3 games after a starting-QB change | 1108 | -0.0522 | -0.0131 | 0.0281 | 0.1540 | 0.7700 | False |
| offense: points minus close-implied team total | 4526 | -0.0049 | 0.0046 | 0.0122 | 0.4285 | 1.0000 | False |
| defense: points allowed minus implied | 4526 | -0.0112 | -0.0196 | 0.0127 | 0.5075 | 1.0000 | False |

Mean ATS residual in the 3 games after a starting-QB change: -1.33 points (1,164 team-games).

## F. Independent line source

| source | test | n_rows | corr | null_mean | null_sd | p |
|---|---|---|---|---|---|---|
| AusSportsBetting close, 2014-2024 | P1 spread errors | 6020 | -0.0094 | -0.0022 | 0.0119 | 0.5420 |
| AusSportsBetting close, 2014-2024 | P2 total errors | 6020 | -0.0117 | -0.0142 | 0.0123 | 0.8270 |
| AusSportsBetting close, 2014-2024 | recent line moves -> next ATS (descriptive) | 6020 | 0.0094 | nan | nan | nan |

## G. Published research

Gray and Gray (1997, *Journal of Finance* 52(4), 1725-1737, "Testing Market Efficiency: Evidence from the NFL
Sports Betting Market", abstract checked at UQ eSpace): probit betting strategies built on team performance
measures were profitable in sample, only partly confirmed out of sample, and "widely documented inefficiencies in
this market tend to dissipate over time." An effect indistinguishable from zero in 2014-2024 is what
that finding predicts for later data. (Which recent-form variables they used was not checked beyond the abstract.)
