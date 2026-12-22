# Experiment log

One immutable record per executed experiment, including failures. The log is **append-only**: entries are never edited or deleted after results exist; corrections, deviations and invalidations are appended as new dated lines under the entry.

Adapted from sports-analytic-skills `skills/experiment-log/SKILL.md` (create-before-execution, schema, decision rules, invalidation handling) and `skills/experiment-log/references/log_schema.md`.

## Rules

| # | Rule |
|---|---|
| E1 | Create the entry **before** fitting: hypothesis, charter, primary metric, baselines and success rule are frozen first. |
| E2 | Log every run, including failed, abandoned and losing ones. Winner-only logging is a violation. |
| E3 | A changed target, T, population, metric, fold table or hypothesis means a **new experiment id**. |
| E4 | Post-hoc metrics are labelled `post-hoc` and cannot drive the decision. |
| E5 | When leakage or a validation violation is found later, append an `invalidated` line to every affected entry; the repaired run gets a new id linking back. |
| E6 | Comparisons are valid only when target, T, data snapshot, rows, folds and metrics match. |

Storage location and a helper to create entries are **to be enforced in step 3** (proposed: one Markdown or YAML file per entry under a versioned `experiments/` directory, plus an index). This document defines the format only; entries never go in this file.

## Required fields

```text
experiment_id:            YYYYMMDD-<slug>-<nn>
created_at_utc / operator
hypothesis and expected direction (falsifiable)
target / grain / eligible population / prediction timestamp rule T
data: source tables, snapshot id or query, data window, checksum; holdout manifest id (excluded)
features: registry version and list of admitted features
validation charter ref: fold table id, embargo, inner tuning scheme
primary metric (+ direction), secondary diagnostics, success rule
baselines (ladder rungs, predictive_modeling.md)
model family / config / hyperparameter search space / seeds
code commit / environment lock / exact command
status: planned | running | completed | failed | invalidated
per-fold results table (below) and pooled result with game-clustered CI
calibration verdict (calibration_check.md)
leakage audit verdict (leakage_audit.md)
holdout access: none | yes (log line ref)
deviations from plan
decision: keep | discard | follow-up | invalid; reason; next action
artifacts: prediction files (OOF), fitted models, checksums
```

Per-fold table:

```text
fold | train_period | test_period | games | rows | baseline_primary | candidate_primary | diff | secondary | calibration | warnings
```

## Decision rules

| Decision | When |
|---|---|
| `keep` | predeclared success rule met on the locked evaluation, leakage audit `CLEAN` |
| `discard` | fails the baseline or success rule, or adds complexity without gain |
| `follow-up` | plausible signal with one named uncertainty and one concrete next test |
| `invalid` | leakage, execution failure, charter violation or incomparable rows |

## Template entry

```text
experiment_id:     20261118-elo-margin-baseline-01
created_at_utc:    2026-11-18T00:00:00Z
operator:          <name>
hypothesis:        As-of Elo with MOV and season regression lowers margin MAE vs the constant baseline on 2016-2024 weekly walk-forward. Direction: lower MAE.
target/grain/T:    home margin; one row per game; T = kickoff_utc - 24h
population:        regular season + postseason, cancelled games excluded
data:              schedule/results snapshot <id> sha256 <...>; window 2012-2024; holdout manifest <id> excluded
features:          registry v<..>: elo_diff, is_neutral
charter:           fold table <id>: season outer folds, weekly refit, 3 min train seasons, embargo = results + stat-correction allowance
primary metric:    MAE (lower better); secondary RMSE, bias by season, spread bucket
success rule:      MAE lower than rung 0 on >= 6/9 test seasons and paired game-bootstrap 95% CI of diff < 0
baselines:         rung 0 constant mean home margin; rung 1a market at T (report only)
config:            K=20, HFA=<fit in-fold>, MOV multiplier, regression 1/3 to mean; seed 0
code/env/command:  <commit> / <lockfile hash> / <command>
status:            planned
--- appended after run ---
results:           <per-fold table>; pooled MAE <..> [CI]
calibration:       n/a (point model) | <verdict>
leakage audit:     <verdict>, <auditor>, <date>
holdout access:    none
deviations:        none
decision:          <keep|discard|follow-up|invalid> because <...>; next: <...>
artifacts:         <OOF prediction path> sha256 <...>
```

## Entries

Until the per-entry `experiments/` directory exists, step-3 entries are appended here (append-only).

### 20261119-step3-game-models-01

```text
experiment_id:     20261119-step3-game-models-01
created_at_utc:    2026-11-19T00:00:00Z (charter written with the code, before the first full 2015-2024 run)
operator:          Claude (workstream 2), for the step-3 lead
hypothesis:        On season walk-forward with weekly refits, each rung-2/3 model (Kalman margin rating, offense/defense
                   Bayesian Kalman, Ridge, XGBoost) has lower margin MAE than the ported Elo baseline (rung 1c), and all
                   beat the constant baseline (rung 0). Direction: lower MAE / log loss.
target/grain/T:    home margin (primary), total, P(home win); one row per game; T = kickoff_utc - 24h
population:        all REG + postseason games of test seasons 2015-2024 (2,743 games); no cancelled games in source
label rule:        label_available_at_utc = next Wednesday 12:00 US/Eastern after kickoff; ties count in MAE, dropped
                   from log loss/Brier
data:              nflverse games.csv cache data/raw/nflverse_games.csv (sha256 in docs/results/step3_walkforward.md),
                   seasons 1999-2024; holdout manifest nfl_games_2025_v1 excluded by the loader; 2026 dropped
features:          registry v1 in src/nfl_market/models/features.py (status proposed): as-of Elo, Elo gap/fair margin,
                   ported Kalman fair margin/variance, last-8 and season-to-date points for/against, previous-season
                   points, games played, rest (REVIEW: final schedule), schedule flags, week, league scoring level and
                   last-256 total/margin. Excluded: nflverse lines/odds (unknown capture time), qb ids (post-game),
                   weather (observed).
charter:           fold table season_wf_weekly_v1 (src/nfl_market/models/folds.py): outer test seasons 2015-2024,
                   >= 3 training seasons (history from 1999), weekly rolling origin, refit before every week on games
                   with label < week's first T; embargo none beyond the label rule; V2/V3/holdout asserted per origin
inner tuning:      Ridge alpha in {1,10,100,1e3,1e4} per target on inner split (seasons < V -> V, V = last training
                   season with its Super Bowl), once per outer fold; same split gives Ridge/XGB residual SDs.
                   Elo, Kalman, XGB settings fixed a priori = frozen constants ported from wbblanck/nfl-betting-model
                   (elo_constants.json, batch1_constants.json, xgb.py PARAMS, 100 trees per batch4_model.json).
                   bayes_od_v1 constants fixed a priori (docstring).
primary metric:    margin MAE (lower better); secondary RMSE, bias, total MAE, home-win log loss and Brier, by fold,
                   pooled, clean seasons, REG/postseason/2020 slices
success rule:      candidate beats Elo if the paired game-clustered bootstrap 95% CI (B=2000) of the MAE difference is
                   below 0 and it is lower on a majority of the 10 folds
baselines:         rung 0 constant_v1; rung 1c elo_v1; rung 1b nflverse line reported separately as a labelled
                   benchmark ("nflverse line, capture time unknown"), not a model
models/seeds:      constant_v1, elo_v1, kalman_gs_v1, bayes_od_v1, ridge_v1, xgb_v1 (seed 0, nthread 1)
code/env/command:  uncommitted step-3 working tree on branch claude/project-thread-4716zq; python 3.13, pandas 3.0.5,
                   xgboost 3.4.1; `python scripts/run_walkforward.py`
status:            completed
--- appended after run (2026-11-19) ---
results:           docs/results/step3_walkforward.md (per-fold, pooled, clean-season and slice tables, bootstrap CIs).
                   Pooled margin MAE: constant 10.963, elo 10.176, kalman_gs 10.152, bayes_od 10.161, ridge 10.144,
                   xgb 10.190; nflverse-line benchmark 9.821. Margin MAE minus Elo: kalman -0.025 [-0.089, +0.036],
                   bayes_od -0.015 [-0.096, +0.065], ridge -0.033 [-0.095, +0.029], xgb +0.013 [-0.059, +0.089].
                   Total MAE minus Elo: ridge -0.190 [-0.285, -0.096] (9/10 folds), xgb -0.209 [-0.312, -0.104] (10/10).
calibration:       not assessed here (distributions workstream consumes the OOF file)
leakage audit:     REVIEW REQUIRED (author checks only: fold assertions, as-of feature construction with
                   assert_point_in_time, future-perturbation tests in tests/test_models_step3.py; reviewer pending)
holdout access:    none (no read_holdout call; loader excludes 2025)
deviations:        V5 caveat declared up front: ported constants were chosen by the source repo on 2016-2020 (Elo,
                   Kalman) / 2016-2021 (XGB tree count), so those folds are not nested for the ported models;
                   clean-season slice (2015, 2022-2024) reported alongside. QB and EPA features unavailable.
decision:          follow-up. Margin: no candidate beats Elo (all CIs cover 0), keep Elo as the margin baseline (P6).
                   Total: Ridge and XGBoost beat Elo's NB-implied total on pooled and clean seasons. Next: pre-game QB
                   and EPA features; in-fold refit of ported constants to remove the V5 caveat; leakage review.
artifacts:         data/processed/step3_oof_predictions.parquet (gitignored), 16,458 rows, sha256 cb2d2c5de84b64d653ea09401fd816696aa9208ccbaa7db245d0364ee88246db
```

### 20261119-step4-stacking-01

```text
experiment_id:     20261119-step4-stacking-01
created_at_utc:    2026-11-19T17:45:00Z (design and primary objective fixed in code before any test-season score)
operator:          Claude (step-4 stacking agent), for the step-4 lead
hypothesis:        A simplex-weighted stack (stack_v1) of elo_v1, kalman_gs_v1, ridge_v1, xgb_v1 (margin) and elo_v1,
                   ridge_v1, xgb_v1 (total) has lower margin/total MAE and home-win log loss than elo_v1 and than the
                   best single component on the same games. Direction: lower is better. Expectation: small or no gain.
target/grain/T:    home margin, total, P(home win); one row per game; T = kickoff_utc - 24h (inherited from step 3)
population:        test seasons 2018-2024 (1,942 games; 2015-2017 are weight history only: >= 3 training seasons)
data:              data/processed/step3_oof_predictions.parquet (experiment 20261119-step3-game-models-01; 16,458 rows)
                   + nflverse cache for outcomes/label times; holdout nfl_games_2025_v1 refused; 2026 not read
charter:           season-level walk-forward: weights for S fit on OOF rows of seasons < S with prediction time and
                   label time < S's first T (distributions.evaluate.training_rows); no weekly refit inside S
method:            non-negative weights summing to 1, no intercept; primary objective squared error (exact active-set
                   QP); variants reported separately: MAE objective (stack_mae_v1), bayes_od_v1 as fifth candidate
                   (stack_b5_v1); baseline stack equal weights (stack_eq_v1). Win prob: K1 margin distribution refit per
                   S on prior rows' stack margin, P(M>0)/(1-P(M=0))
primary metric:    margin MAE; secondary total MAE, home-win log loss/Brier, ECE (10 bins), K1 PIT/coverage, cover
                   calibration at the nflverse line (capture time unknown; context only)
success rule:      "beats" only if paired game-clustered bootstrap 95% CI (B=2000) excludes 0 below AND majority of folds
code/env/command:  uncommitted step-4 working tree on branch claude/project-thread-5axwmr; `python scripts/run_stacking.py`
status:            completed
--- appended after run (2026-11-19) ---
results:           docs/results/step4_stacking.md, docs/results/step4_model_health.json. Pooled 2018-2024 margin MAE:
                   stack_v1 10.211, stack_eq_v1 10.185, elo 10.221, kalman_gs 10.192, ridge 10.198, xgb 10.265.
                   stack_v1 minus elo -0.009 [-0.074, +0.056] (3/7 folds); minus best single (kalman_gs) +0.020
                   [-0.020, +0.057] (4/7). Total MAE stack_v1 10.743: minus elo -0.250 [-0.354, -0.136] (7/7, beats);
                   minus best single (xgb) -0.015 [-0.055, +0.024] (4/7). Home-win log loss 0.6371 vs elo 0.6369,
                   +0.000 [-0.004, +0.005]. Equal weights margin minus elo -0.035 [-0.086, +0.018] (3/7).
calibration:       P(home win) ECE 0.030 (elo 0.016); K1 PIT mean 0.492, coverage 50/80/95 = 0.535/0.808/0.951;
                   cover log loss at the nflverse line 0.713 (all components 0.711-0.716, worse than 0.693).
                   Verdict usable-with-caveats (2019 PIT mean 0.450; inherits step-3 distribution caveats).
leakage audit:     REVIEW REQUIRED (author checks: future-perturbation and late-label tests in tests/test_stacking.py;
                   validate_predictions train_end_utc < prediction_time_utc on every row)
holdout access:    none
deviations:        none from the charter; V5 caveat inherited for 2018-2021 folds; clean seasons = 2022-2024 (2015 is
                   not scored)
decision:          follow-up. No stack beats elo_v1 or the best single model on margin or win probability; the total
                   stack beats Elo's NB total (as ridge/xgb already did in step 3) but not xgb_v1. stack_v1 stays
                   experimental; it is a convenience blend for pricing, not a promoted improvement. Forward weights
                   (2015-2024): margin elo 0.081, kalman_gs 0.432, ridge 0.201, xgb 0.286; total ridge 0.540, xgb 0.460
                   (config/models/stack_v1_weights.json).
artifacts:         data/processed/step4_stack_predictions.parquet (gitignored), 1,942 rows, sha256
                   0164302238b75b37e8e25e3d942d1007e1e395187c56be8aebd216361b5ecb4a
```

### 20261125-v2-epa-qb-01

```text
experiment_id:     20261125-v2-epa-qb-01
created_at_utc:    2026-11-25T21:45:00Z
operator:          Claude (requested by Will)
hypothesis:        nflverse EPA team form and pre-game QB status lower margin/total MAE and win log loss of the
                   feature models (ridge, xgb) on the step-3 fold table. Direction: lower.
target/grain/T:    home margin, total, P(home win); one row per game; T = kickoff_utc - 24h
data:              nflverse games.csv; nflverse play-by-play 1999-2024 and injuries 2009-2024 reduced to panels
                   (data/raw/nflverse_ext/manifest.json sha256 per file); 2025 never downloaded
features:          registry v2 (feature_rules.md): *_epa_l8, *_epa_ewm, *_pass_epa_ewm, qb_out, qb_epa (both sides)
charter:           season_wf_weekly_v1, test seasons 2015-2024; constants fixed before the first scored run
success rule:      paired game-clustered bootstrap 95% CI (B=2000) of v2 minus v1 below 0
code/env/command:  scripts/experiments/recommendations_backtest.py (exploratory run), then scripts/run_walkforward.py and
                   scripts/run_stacking.py on the production classes (ridge_v2, xgb_v2, stack_v2)
status:            completed
--- appended after run (2026-11-26) ---
results:           docs/results/experiments/recommendations_backtest.md; docs/results/step3_walkforward.md. Pooled
                   2015-2024: ridge_v2 margin MAE 10.110 (ridge_v1 10.144), total 10.678 (10.792), log loss 0.631
                   (0.634); xgb_v2 margin 10.142 (xgb_v1 10.190), total 10.661 (10.773). Exploratory run CIs: ridge
                   EPA+QB total -0.114 [-0.166, -0.058], log loss -0.003 [-0.006, -0.001], margin -0.035 [-0.081,
                   +0.011]; xgb EPA+QB margin -0.047 [-0.080, -0.013], total -0.110 [-0.175, -0.048]. nflverse line
                   9.821 / 10.444. stack_v2 (docs/results/step4_stacking.md) margin 10.166 vs best single ridge_v2
                   10.156; total 10.635.
beyond the line:   (pred - line) does not predict (result - line) for any model, spreads or totals; ATS/OU hit
                   rates 47.6%-52.1%.
leakage audit:     REVIEW REQUIRED (author checks in tests/test_external_features.py; injury rows without
                   date_modified treated as available)
holdout access:    none
decision:          keep as production feature models (Will, 2026-11-25): ridge_v2 is the default pricing model and
                   stack_v2 replaces stack_v1. Not an edge over the close. LightGBM and fitted Kalman discarded.
```

```
experiment_id:     20261126-ebm-ngboost-01
created_at_utc:    2026-11-26T04:10:00Z
operator:          Claude (requested by Will)
hypothesis:        (1) an EBM on the xgb_v2 features is as accurate as ridge_v2/xgb_v2 and shows whether XGBoost's
                   learned relationships are sensible; (2) NGBoost per-game sigma improves margin/total pmf log score
                   over production (k1 margin, t total on ridge_v2 means). Direction: lower MAE, better log score.
target/grain/T:    home margin, total; one row per game; T = kickoff_utc - 24h
data:              nflverse games.csv; nflverse_ext panels (as 20261125-v2-epa-qb-01); step3 OOF predictions
charter:           test seasons 2015-2024, season-level refits (xgb season-refit control); distributions scored
                   2018-2024; settings fixed in the script docstring before the first scored run
success rule:      (season, week)-clustered bootstrap 95% CI (B=2000) of the difference excludes 0 in the good direction
code/env/command:  python scripts/experiments/ebm_ngboost_backtest.py (interpret 0.7.8, ngboost 0.6.1)
status:            completed
results:           docs/results/experiments/ebm_ngboost_backtest.md. EBM MAE margin 10.133 / total 10.666 vs ridge_v2
                   10.110 / 10.678 (CIs include 0). NGBoost sigma-only log score -0.171 margin, -0.066 total vs
                   production; NGBoost full -0.127 / -0.013 (all CIs below 0); corr(sigma, |resid|) about 0.
                   Diagnostic: signs agree across EBM/XGB/Ridge; xgb_v2 home-QB-out effect -1.0 pts vs EBM -3.0,
                   Ridge -4.0.
holdout access:    none
decision:          not adopted (EBM kept as a diagnostic only); production distributions unchanged. xgb QB-out
                   under-reaction recorded as a follow-up candidate.
```

```
experiment_id:     20261129-availability-01
created_at_utc:    2026-11-29T21:00:00Z
operator:          Claude (requested by Will)
hypothesis:        missing non-QB regulars (OL, WR, TE, RB, EDGE, IDL, LB, CB, S) improve ridge_v3 margin/total
                   accuracy, both from the injury report known at T (inj) and from game-day absences (miss, a
                   stand-in for the ~90-minute inactive list); and the line does not fully price them.
target/grain/T:    home margin, total; one row per game; T = kickoff_utc - 24h (miss is game-day info, labelled)
data:              nflverse games.csv; nflverse_ext panels; nflverse depth charts and participation (2016+, not PFR)
features:          features.availability (regular = >= 50% unit snap share over last 4 games; per-group sum of
                   missing regulars' shares + OL-cluster flag), constants fixed before the first scored run
charter:           step-3 fold table, test seasons 2017-2024 (participation starts 2016)
success rule:      paired game bootstrap 95% CI (B=2000) vs ridge_v3 excludes 0 in the good direction
code/env/command:  python scripts/experiments/availability_backtest.py
status:            completed
results:           docs/results/experiments/availability_backtest.md. MAE margin: inj +0.013 [-0.040, 0.066],
                   miss +0.001 [-0.052, 0.054]; MAE total: inj +0.083 [0.036, 0.133] (worse), miss +0.038
                   [-0.018, 0.093]. Nothing beyond the line. The nflverse close moves about -1.0 pt per missing
                   offensive regular (share 1.0) and -0.5 to -0.7 per defensive one; SBRO open->close moves the
                   same way (news is absorbed during the week).
                   post-hoc: (margin - close) on game-day absences -0.59 [-1.00, -0.18] offense, -0.45 [-0.83, -0.08]
                   defense (one of several regressions). Out-of-sample check (availability_close_check.py,
                   expanding-window fit, 2018-2024): ATS hit 47-53%, slopes not significant, so the lead did not hold.
holdout access:    none
decision:          recommended not to adopt and not to build an automated inactives re-price for betting (the close
                   already absorbs inactives); awaiting Will.
```

```
experiment_id:     20261129-segments-01
created_at_utc:    2026-11-29T21:45:00Z
operator:          Claude (requested by Will)
hypothesis:        some segment of games (side, home/away, divisional, spread/total size, week, rest, short week,
                   bye, TV slot, venue, forecast weather, QB out, travel, favourite's last result, model-vs-line gap,
                   model pick) or 2-way combination lets ridge_v3, or a simple side rule (favourite/dog, home/away,
                   under/over), beat the nflverse close-like line ATS or O/U at -110.
target/grain/T:    ATS / O/U result vs nflverse line; one row per game; ridge_v3 OOF predictions at T = kickoff - 24h
data:              segment_oof.py (ridge_v3 walk-forward 2015-2024, archived day-ahead forecasts from 2018-09)
charter:           discovery 2015-2020, confirmation 2021-2024; min 100 graded discovery bets per test
success rule:      BH q=0.10 on discovery (two-sided binomial vs 50%), then the BH survivors + 20 best discovery
                   p-values re-scored on 2021-2024 in the same direction: hit > 52.38% and one-sided p < 0.05/k
                   (Bonferroni). Correlation-aware null: 500 per-game coin-flip permutations.
code/env/command:  python scripts/experiments/segment_oof.py && python scripts/experiments/segment_search.py
status:            completed
results:           docs/results/experiments/segment_search.md. 2,702 primary tests (+11,564 3-way): 0 BH survivors;
                   fewer p<0.01 hits than the permutation null median (10 vs 18); best p no better than chance
                   (84% of null runs had a smaller one). Of 20 carried to 2021-2024, 6 beat 52.38%, none passed
                   Bonferroni. No segment survives.
holdout access:    none
decision:          nothing to adopt. Post-hoc watch list (primetime/MNF unders, model side off a bye, away team when
                   total 49+) only as forward-tracking candidates; awaiting Will.
```

```
experiment_id:     20261129-anchor-totals-01
created_at_utc:    2026-11-29T22:15:00Z
operator:          Claude (requested by Will)
hypothesis:        (#1) starting from the opening line and letting the model only nudge it (blend w tuned on earlier
                   seasons, or a ridge on result minus the opening line) is more accurate than ridge_v3 and its
                   bets at the opening number beat the close; (#3) pace / play volume / neutral pass rate / total SD
                   features make ridge_v3's totals more accurate and less compressed.
target/grain/T:    margin and total; one row per game; T = kickoff - 24h (ridge_v3 family) or kickoff - 6 days
                   (ridge_v2_open, honest at open)
data:              nflverse games + panels (new team_game_pace panel); AusSportsBetting open/close lines (Pinnacle
                   to Feb 2018, bet365 after; personal-use file kept local in data/raw, never committed)
charter:           walk-forward 2015-2024 (2015 OOF only tunes blend weights), scored 2016-2024, 2,476 games
success rule:      5 primary tests, Bonferroni (99% week-cluster bootstrap): P1/P2 ridge_v3_anch vs ridge_v3 abs
                   error margin/total; P3 ridge_v3_pace vs ridge_v3 abs total error; P4/P5 mean CLV of
                   ridge_v2_open_anch bets at the opening number with |edge| >= 1, spreads/totals.
code/env/command:  scripts/experiments/asb_lines.py, anchor_oof.py (x4 models), anchor_backtest.py
status:            completed
results:           docs/results/experiments/anchor_totals_backtest.md (+ anchor_totals_findings.md). P1 passes
                   (margin MAE -0.17 [-0.25, -0.08]) but the anchored margin is only as accurate as the opening line
                   itself (9.93 vs 9.91); P2 fails (-0.02); P3 fails (+0.00); P4 fails (+0.29, 99% CI incl. 0); P5
                   untestable (9 bets: the tuned total weight is ~0.1). ridge_v3 totals are not mis-scaled
                   (calibration slope 0.99); P(over) at the close is worse than a coin for every model. Post-hoc
                   lead: the honest-at-open model's own bets at the opening total beat the close by 0.57 pts
                   (95% CI 0.46-0.68), every season, on Pinnacle opens too, vs 0.18 for a naive control.
holdout access:    none
decision:          nothing adopted; default stays ridge_v3. Proposed to Will: shrink paper-pick prices toward the
                   market, and a forward test of early totals bets scored by CLV against our captured close.
```

```
experiment_id:     20261130-open-lines-01
created_at_utc:    2026-11-30T02:58:00Z (pre-registration committed in dec572c before any 2026 Pinnacle history was read)
operator:          Claude (requested by Will)
hypothesis:        (P1) ridge_v2_open totals bet at the Pinnacle line at t_bet = max(open, kickoff - 6d) beat the
                   locked 15-minute Pinnacle close by more than a naive league-average control AND beat the vig
                   (CLV-EV > 0); (P2) the same for spreads. Out-of-sample confirmation of the post-hoc lead in
                   20261129-anchor-totals-01.
target/grain/T:    line CLV and CLV-EV per bet; ridge_v2_open T = kickoff - 6 days
data:              OddsPapi Pinnacle (pinnacle+30) change log for settled 2026 games, encrypted on market-data;
                   2025 holdout fixtures refused before any request
charter:           docs/methodology/preregistration_open_lines.md (definitions, B=10,000 week bootstrap, Holm over
                   P1/P2, min 60 bets, kill rule)
code/env/command:  .github/workflows/open-lines.yml (backfill_oddspapi.py, experiments/open_lines_test.py)
status:            completed (run 46346247243, 2026-11-30 03:40 UTC)
results:           docs/results/experiments/open_lines_2026.md. 177 games, 3,198,757 Pinnacle records. P1 totals:
                   140 bets, line CLV +0.01 (naive -0.38; diff +0.39, one-sided 95% lower 0.22), CLV-EV -3.5%
                   (lower -5.1%) -> fail. P2 spreads: 140 bets, line CLV +0.17 (naive +0.13), CLV-EV -1.9% -> fail.
holdout access:    none (kept closed: nothing to confirm)
decision:          discard. Kill rule met: no forward predictions; recommend removing the early-totals paper line
                   from the picks page (needs Will's OK). The PR 19 +0.57 lead did not survive a sharp close.

experiment_id:     20261130-repeat-signal-01
created_at_utc:    2026-11-30T02:40:00Z
operator:          Claude (requested by Will)
hypothesis:        errors carry over week to week, so an adaptive model (ratings updated after every game, a
                   self-tuning market blend) has something to learn: (P1) market spread errors persist by team,
                   (P2) market total errors persist by team, (P3) ridge_v3's misses persist by team, (P4) ridge_v3's
                   weekly skill against the close persists.
target/grain/T:    team-game ATS / total / ridge_v3 residuals vs the team's previous-3 mean (P1-P3); weekly mean of
                   (model - close) x (result - close) (P4); ridge_v3 OOF T = kickoff - 24h
data:              nflverse games (closing spread_line / total_line, capture time unknown); ridge_v3 walk-forward OOF
charter:           2015-2024, 2,743 games; Bonferroni over 4 tests (alpha 0.0125), 2,000 within-season shuffles
code/env/command:  python scripts/experiments/repeat_signal.py
status:            completed
results:           docs/results/experiments/repeat_signal.md. No test passes (all p > 0.45; every correlation within
                   one null SD of the shuffle). Other windows (1, 6 games, EWMA) also ~0. Correcting the close by
                   the team's recent ATS residual (slope fit on earlier seasons) loses 0.006 pts/game.
holdout access:    none
decision:          stop rule met: no adaptive model built into the picks page. Unmerged adaptive build kept as a
                   patch in the project files (market-hawk/adaptive/), not in the repo.
```

```
experiment_id:     20261130-repeat-signal-audit-01
created_at_utc:    2026-11-30T05:40:00Z
operator:          Claude (requested by Will)
hypothesis:        the null result of 20261130-repeat-signal-01 is real, not a blind spot: (A) the test has power
                   against a bettable carry-over; (B) an independent implementation reproduces it; (C) no carry-over
                   after adjusting for opponents; (D) ML state-space drift of team ATS mispricing is zero; (E) no
                   carry-over in weeks 2-6, after QB changes, or in offense / defense separately; (F) same answer on
                   an independent line source.
target/grain/T:    team-game ATS / total / ridge_v3 residuals; game-level opponent-adjusted ridge signal
data:              nflverse games + ridge_v3 OOF; nflverse QB panel; AusSportsBetting closes 2014-2024 (Pinnacle to
                   Feb 2018, bet365 after; personal-use file kept local, aggregates only)
charter:           2015-2024 (F: 2014-2024); permutation nulls (2,000; C: 500); Holm over the 5 splits in E
code/env/command:  python scripts/experiments/repeat_signal_audit.py (~15 min)
status:            completed
results:           docs/results/experiments/repeat_signal_audit.md. (A) planted carry-over of SD 2.5 pts is the
                   first bettable size (top-20% ATS 52.8%) and is detected 81.5% of the time; SD 2.0 (51.5%, not
                   bettable) 39%. (B) reproduces P1-P3 to 4 dp. (C) corr -0.014, p 0.48. (D) ML puts team ATS
                   mispricing level and drift at 0 (LR p 0.75); ridge_v3 has a 0.74-pt season-level team miss, not
                   significant (p 0.54). (E) nothing passes Holm (QB change -0.05, p 0.15 raw). (F) P1 -0.009 p 0.54,
                   P2 -0.012 p 0.83. Gray and Gray (1997): NFL inefficiencies dissipate over time, consistent.
holdout access:    none
decision:          verdict of 20261130-repeat-signal-01 stands; no adaptive model. Reference reading: Will's quant
                   list (Labbe ch. 8, Sarkka 6.1, Bayes Rules ch. 15, Palomar 3.6).
```

```
experiment_id:     20261209-totals-models-01
created_at_utc:    2026-12-09T20:45:00Z
operator:          Claude (requested by Will)
hypothesis:        Will asked why the default totals model (ridge_v3) is not xgb_v2, whose pooled total MAE is 0.017
                   lower than ridge_v2's, and asked for every sensible variant to be tried. H1: a tree model that also
                   sees the weather columns (xgb_v3) or an equal-weight blend with ridge_v3 has lower total MAE than
                   ridge_v3. Direction: lower. Margin and win log loss are secondary and must not get worse.
target/grain/T:    game total (primary), home margin and P(home win) (secondary); one row per game; T = kickoff - 24h
data:              nflverse games.csv; nflverse_ext panels (EPA, injuries, game_weather); step-3 OOF predictions of
                   the production models; recorded weather for test rows (optimistic for every weather model alike,
                   so the comparison between weather models is fair; see weather_forecast_backtest.md for forecasts)
features:          ridge_v3 / xgb_v2 sets plus wx_outdoor, wx_wind, wx_wind_10, wx_cold, wx_precip
charter:           season_wf_weekly_v1, test seasons 2015-2024, 2025 never read; clean seasons 2015, 2022-2024
candidates (all fixed here, before the first scored run; nothing is tuned on results):
                   xgb_v3          xgb_v2 settings + weather columns
                   xgb_v3_shallow  depth 2, 200 trees, lr 0.03, other settings as xgb_v3
                   xgb_v3_deep     depth 4, 300 trees, lr 0.02, other settings as xgb_v3
                   xgb_v3_huber    xgb_v3 with objective reg:pseudohubererror, huber_slope 10
                   ridge_v3_int    ridge_v3 + wx_wind_10 x (home+away pass EPA), wx_precip x (home+away offence EPA),
                                   wx_cold x (home+away offence EPA)
                   blend_rx3       equal weights ridge_v3 + xgb_v3
                   blend_rx2       equal weights ridge_v3 + xgb_v2
                   blend_rxe3      equal weights ridge_v3 + xgb_v3 + elo_v1 (total components of stack_v2, weather added)
                   Not run (reason): LightGBM and CatBoost (lgbm lost to xgb on totals in the 2026-11-25 run), neural
                   nets and BART (skipped by Will 2026-11-26), fitted stack weights (stack_v2 already reported).
primary metric:    pooled total MAE; paired game-clustered bootstrap (clusters = season-week, B=2000) of candidate minus
                   ridge_v3, also versus xgb_v2
success rule:      keep only if the 99% interval (nine comparisons, so stricter than 95%) of candidate minus ridge_v3
                   total MAE is below 0 and the candidate is better in at least 7 of 10 seasons; margin MAE and win log
                   loss CIs must not be above 0. Anything else is discard or follow-up. Results are descriptive
                   (post-hoc labelled) beyond this rule.
baselines:         ridge_v3 (default), xgb_v2, ridge_v2, elo_v1, nflverse closing line (benchmark only)
code/env/command:  scripts/experiments/totals_models_compare.py run <model> (one process per model), then
                   scripts/experiments/totals_models_compare.py report
status:            completed 2026-12-09
results:           pooled total MAE (ridge_v3 10.631): xgb_v3 10.626, xgb_v3_shallow 10.619, xgb_v3_deep 10.686,
                   xgb_v3_huber 10.612, ridge_v3_int 10.626, blend_rx3 10.607, blend_rx2 10.618, blend_rxe3 10.654
                   (xgb_v2 10.661, ridge_v2 10.678). Best paired diff vs ridge_v3: blend_rx3 -0.024 [-0.056, +0.006],
                   99% [-0.066, +0.014], 6/10 seasons. Full table: docs/results/model_comparison.md
decision:          discard all eight candidates (keep rule not met); ridge_v3 stays the default
deviation:         xgb_v3_huber diverged (predicted totals ~720) with the xgboost default base_score, so base_score
                   was set to 45.0 (total) and 2.0 (margin) for that model only. Nothing else about the plan changed.
holdout:           2025 and 2026 not read
note:              an earlier run (weather_forecast_backtest.md) had already scored xgb_wx on 2019-24; this run covers
                   2015-24 and adds the other variants
```

```
experiment_id:     20261210-blend-2026-backfill-01
date:              2026-12-10 (plan written before the first scored run)
question:          On the 2026 games already played, is the equal-weight ridge_v3 + xgb_v3 blend a better totals
                   model than ridge_v3, and is it better as a paper bettor at the closing prices?
why:               Will (2026-12-10) asked for a tracked blend; weeks before the tracker starts can be rebuilt because
                   the Open-Meteo Previous Runs archive covers 2026 (checked for Buffalo 2026-09-10 and 2026-11-20..12-09;
                   all 23 outdoor stadiums fetched in full) and nflverse has closing totals and prices for all of them.
data:              2026 games weeks 1-13 that are final (193). Models trained walk-forward by week on 1999-2024 plus
                   completed 2026 games (production behaviour; 2025 excluded as the holdout). Test rows use the archived
                   day-ahead jma_gsm forecast over kickoff .. +3 h (4 hours), as in production; training rows use
                   recorded weather. Un-anchored predictions, compared with the nflverse closing total.
candidates:        ridge_v3, xgb_v3, blend_rx3 = mean(ridge_v3, xgb_v3). Nothing tuned.
primary metric:    average absolute miss on the total, blend minus ridge_v3, paired by game, bootstrap by week.
secondary:         1-unit paper totals at the nflverse closing over/under price on the model's side when the model is
                   >= 1 point from the closing total (blend and ridge_v3 separately), and on every game.
decision rule:     none. Descriptive only. 193 games give a standard error of about 0.065 on the paired miss
                   difference, so a gap of 0.024 cannot be resolved; this is a sanity check on out-of-sample 2026 data,
                   not a basis for adoption. Not pooled with the forward tracker (separate data, same models).
holdout:           2025 and later holdout rows not read. 2026 is forward-only data; these games were not used for choosing
                   or tuning any model.
code/command:      scripts/experiments/blend_2026_backfill.py
status:            completed 2026-12-10
results:           193 final games, weeks 1-13. Average miss on the total: blend 11.141, xgb_v3 11.121, ridge_v3 11.251,
                   nflverse close 10.516. Blend minus ridge_v3 -0.110 [95% -0.264, +0.022] (bootstrap by week), better in
                   10 of 13 weeks; xgb_v3 minus ridge_v3 -0.130 [-0.363, +0.079]. Both models are behind the close
                   (ridge_v3 +0.735 [+0.322, +1.129], blend +0.625 [+0.238, +0.972]). Paper totals at nflverse closing
                   prices, all games: ridge_v3 91-102, -19.00u (-9.8%); blend 88-105, -24.74u (-12.8%). At 1+ point:
                   ridge_v3 70-77, -13.12u; blend 67-78, -16.77u. At 2+ points: ridge_v3 48-61, -17.19u; blend 52-58, -10.46u.
                   Paired SD of the miss difference was 1.06 here (0.90 in the 2015-24 backtest), so the standard error is
                   about 0.076, not the 0.065 written in the plan.
decision:          none (descriptive). Direction agrees with the 2015-24 backtest on accuracy; the betting results show
                   no edge for either model. ridge_v3 stays the picks model.
holdout:           2025 not read. No parameter was changed after seeing the results.
report:            docs/results/blend_2026_backfill.md; analysis script scripts/experiments/blend_2026_backfill_report.py
```

```
experiment_id:     20261210-combos-01
date:              2026-12-10 (list frozen before any combination was scored)
question:          Does any other equal-weight combination of the best single models beat ridge_v3 and the existing
                   blend_rx3 on the 2015-2024 totals, and does it get closer to or profit against the closing line?
data/charter:      same 2,743 games as the 20261209 experiment; step-3 walk-forward predictions plus the 2026-12-09
                   variants; TabPFN v2 from PR 25 (fit once per season, not weekly, flagged in every table). 2025 not read.
combinations:      (all equal weights, fixed here; no others will be scored or reported as candidates)
                   c1 = ridge_v3 + xgb_v3 + tabpfn_v2
                   c2 = xgb_v3 + tabpfn_v2
                   c3 = ridge_v3 + tabpfn_v2
                   c4 = xgb_v3 + xgb_v3_huber + xgb_v3_shallow
                   c5 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow
                   c6 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow + tabpfn_v2
primary metric:    total MAE, candidate minus ridge_v3, paired by game, bootstrap by season-week (2000 draws);
                   also minus blend_rx3. Secondary: gap to the closing line, side win rate and profit per bet at
                   the nflverse closing price.
decision rule:     same as 20261209-totals-models-01: keep only if the 99% interval (six combinations) of candidate minus
                   ridge_v3 total MAE is below 0, better in 7 of 10 seasons, margin MAE and win log loss not worse.
                   Anything else is discard. Results beyond the rule are descriptive.
caveat stated up front: the components were chosen because they scored well on these same games, so any combination of
                   them is optimistic; the list is small (six) and fixed to limit that, not to remove it.
code/command:      scripts/experiments/combos_vs_line.py
status:            completed 2026-12-10
results:           total MAE vs ridge_v3 (10.631): c1 10.59 (-0.042, 95% [-0.080, -0.005], 99% [-0.088, +0.010], 7/10 seasons),
                   c6 -0.043 (99% upper +0.014, 8/10), c3 -0.037 (99% upper +0.011, 9/10), c2 -0.040, c5 -0.031, c4 -0.019.
                   No combination's 99% interval is below zero, so none meets the rule; win log loss was not computed
                   because the first condition already fails. Gap to the closing line 0.14-0.17 for all six (ridge_v3 0.19,
                   blend_rx3 0.16). Side win rate 50.6-51.9%, profit per bet -1.8% to +0.6%, every 95% range includes zero.
decision:          discard all six; ridge_v3 stays the picks model; blend_rx3 stays tracked. Report:
                   docs/results/combos_vs_line.md.
holdout:           2025 not read.
```

```
experiment_id:     20261210-combos-01 (addendum: 2021-2024 re-slice)
date:              2026-12-10, requested by Will after the 2015-2024 results; post-hoc, descriptive only
what:              the same six combinations on 2021-2024 only (1,126 games, 4 seasons); no combination added or changed
results:           total MAE (ridge_v3 10.44): c6 10.40 (-0.037, 95% [-0.096, +0.024], 4/4 seasons), c5 -0.035, c4 -0.031,
                   c1 -0.024, c2 -0.018, c3 -0.009; every 95% interval includes zero. Versus blend_rx3: all within +/-0.015.
                   Side win rate 51.0-52.8%, profit per bet: c2 +1.5%, c4 +1.0%, c6 +0.6%, c5 +0.5%, c1 +0.1%, c3 -1.9%
                   (ridge_v3 -3.3%, xgb_v3 +1.1%); every 95% range runs from about -4% / -8% to +6% and includes zero.
                   Spreads: every combination -3.7% to -5.3% per bet.
decision:          none (the keep rule already failed on 2015-2024). Report: docs/results/combos_vs_line_2021_2024.md
```

```
experiment_id:     20261210-learned-weights-01
date:              2026-12-10, requested by Will ("what if we change the weight, can we keep calibrating?")
hypothesis:        weights learned only from earlier games beat equal weights and ridge_v3 on over/under (total) accuracy
data charter:      step-3 walk-forward predictions plus the 2026-12-09 variants (same files as 20261210-combos-01); TabPFN is left out
                   (fit once per season, shorter history). Scored seasons 2018-2024 (2015-2017 are the first training years). 2025 not read.
components:        ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow (total predictions). Fixed here, no others.
candidates:        (all weights non-negative and sum to 1, fit by least squares on actual total; no intercept)
                   WS = refit once per season on every game of earlier seasons
                   WW = refit before every week on every earlier game (earlier weeks of the same season included), i.e. "keep calibrating"
                   WR = refit once per season on the previous 3 seasons only
references:        EQ = equal weights on the same four (this is combo c5), ridge_v3, closing line
primary metric:    total MAE, candidate minus ridge_v3, paired by game, bootstrap by season-week (2000 draws).
                   Second primary: candidate minus EQ (does learning the weights add anything over equal weights).
                   Secondary: gap to closing line, side win rate and profit per bet at nflverse closing price; weights over time.
decision rule:     keep only if the 99% interval (three candidates) of candidate minus ridge_v3 total MAE is below 0, better in
                   at least 5 of 7 seasons, and margin MAE not worse. Learning weights is only said to "add something" if the
                   95% interval of candidate minus EQ is below 0. Anything else is discard. Everything beyond the rule is descriptive.
caveat stated up front: the four components were picked because they did well on these games, so all rows share that optimism;
                   the weights themselves use no future games.
code/command:      scripts/experiments/learned_weights.py
status:            registered before scoring
```

```
experiment_id:     20261210-learned-weights-01 (results)
status:            completed 2026-12-10
results:           2018-2024, 1,942 games, total MAE vs ridge_v3 (10.57): WS -0.012 (99% [-0.045, +0.020], 5/7 seasons),
                   WW -0.010 (99% [-0.045, +0.025], 5/7), WR -0.011 (99% [-0.049, +0.026], 5/7). Candidate minus EQ: +0.010, +0.011,
                   +0.010 (95% intervals include zero; learned weights better than equal weights in only 1 of 7 seasons).
                   Side win rate: ridge_v3 51.0, EQ 52.2, WS 51.7, WR 51.8, WW 51.8; profit per bet -1.2%, +1.0%, +0.1%, +0.4%, +0.2%,
                   all 95% ranges include zero. Learned weights drop xgb_v3 entirely (near-duplicate of the other xgb variants)
                   and drift toward xgb_v3_shallow over time.
decision:          discard WS, WW, WR; learning the weights adds nothing over equal weights. Report docs/results/learned_weights.md.
amendment:         added after run 1 at Will's request ("we can't use tabpfn?"): same test with tabpfn_v2 as a fifth component
                   (TabPFN predictions exist for all of 2015-2024; the earlier reason for leaving it out, shorter history, was wrong).
                   Post hoc, descriptive. WS -0.020 (99% [-0.085, +0.044]), WW -0.019, WR -0.025 (99% [-0.086, +0.033]); vs EQ
                   +0.009, +0.010, +0.004 (better in 1-2 of 7 seasons). Equal weights of five: miss 10.54, side win 52.6%, profit
                   +1.8% (95% [-2.3, +5.9]), -0.028 vs ridge_v3 (99% [-0.099, +0.046], 6/7 seasons). Learned: win 51.3-51.4%,
                   profit -0.5% to -0.8%. Report docs/results/learned_weights_with_tabpfn.md.
holdout:           2025 not read.
```

```
experiment_id:     20261210-top5-2026-01
date:              2026-12-10, requested by Will ("top 5 total and spread variants vs the top 5 we have right now, win/loss and ROI for 2026 so far")
reading chosen:    "new" = the five best new variants from today's tests; "current" = the five best registered models. Chosen from the
                   2015-2024 ranking (docs/results/model_comparison.md), fixed before any 2026 score of these models was read:
                   totals new: blend_rx3, xgb_v3_huber, blend_rx2, xgb_v3_shallow, ridge_v3_int; current: ridge_v3, xgb_v2, ridge_v2, xgb_v1, ridge_v1
                   spreads new: blend_rx2, blend_rxe3, blend_rx3, ridge_v3_int, xgb_v3_huber; current: ridge_v2, ridge_v3, xgb_v2, ridge_v1, kalman_gs_v1
                   TabPFN is excluded (fit once a season, needs a CI run; it has no 2026 predictions).
data charter:      2026 weeks 1-13 finished games; walk-forward by week; forecast weather (archived day-ahead Open-Meteo) for weather models;
                   bets at nflverse closing line and price, no minimum edge.
decision rule:     none; descriptive only. ~190 games means every ROI range is wide, so no model is adopted or dropped from this.
code/command:      scripts/experiments/top5_2026_run.py then top5_2026_report.py
status:            registered before scoring
holdout:           2025 not read.
```

```
experiment_id:     20261210-top5-2026-01 (addendum: sets re-ranked on 2021-2024)
date:              2026-12-10, requested by Will ("2021-2024 backtest ranking sets") after seeing the 2015-2024-ranked version
sets (fixed from the 2021-2024 walk-forward MAE before the second scoring; same pools as before):
                   totals new: xgb_v3_huber, blend_rx3, ridge_v3_int, xgb_v3, xgb_v3_shallow; current: ridge_v3, ridge_v2, xgb_v2, xgb_v1, ridge_v1
                   spreads new: xgb_v3_shallow, blend_rx3, blend_rx2, xgb_v3_huber, xgb_v3; current: ridge_v2, xgb_v2, ridge_v3, ridge_v1, xgb_v1
caveat:            the 2026 results of the first version had already been read, so this second set is a re-slice, not an independent
                   pre-registration. Descriptive only; no decision rule.
code/command:      python scripts/experiments/top5_2026_report.py 2021
status:            registered before scoring
holdout:           2025 not read.
```

```
experiment_id:     20261210-by-year-01
date:              2026-12-10, requested by Will ("break down each of the models and variants year by year from 2021 to 2026, yearly results and a total")
what:              W-L-P and ROI per model per season for totals and spreads, seasons 2021-2024 and 2026 (weeks 1-13), plus the pooled total.
                   2025 is the locked holdout and is NOT read; the table skips it and says so.
models:            every single model and blend from the comparison (blends are equal-weight means); TabPFN rows exist for 2021-2024 only
                   (no 2026 predictions); models without 2026 predictions (bayes_od_v1, constant_v1, xgb_v3_deep) show 2021-2024 only.
bets:              side of the nflverse closing total/spread, 1 unit at the nflverse price (-110 if missing), pushes refunded, no minimum edge.
decision rule:     none; descriptive only.
code/command:      python scripts/experiments/by_year_table.py
status:            registered before scoring
```

```
experiment_id:     20261210-by-year-01 (addendum: 2026 for the models that had none)
date:              2026-12-10, requested by Will ("backtest c2, blend_rx2, c4, c5, c6 on 2026 for totals and spread closing lines, plus any others not tested on 2026")
what:              2026 weeks 1-13 predictions added for xgb_v3_deep, bayes_od_v1, constant_v1 (weekly walk-forward, scripts/experiments/rest_2026_run.py)
                   and tabpfn_v2 (one fit on 2017-2024, 4 estimators, ridge_v3 features, forecast weather for test rows, scripts/experiments/tabpfn_2026_run.py;
                   2025 not read; not refit weekly, so it never sees 2026 results). c1, c2, c3, c6 are the equal-weight means from the combos experiment.
decision rule:     none; descriptive only. Same bets as before (nflverse closing line and price, no minimum edge).
status:            completed 2026-12-10 (results in docs/results/by_year_table.md)
```

```
experiment_id:     20261210-by-year-01 (addendum 2: TabPFN refit weekly)
date:              2026-12-10, requested by Will ("could TabPFN and the combos be refit weekly?")
what:              tabpfn_v2_wk = TabPFN v2 refit before every week (previous 8 seasons plus the current season's labelled games, season_folds/week_origins
                   rule), 2026 first, then 2021-2024. Combos with weekly TabPFN (c1w, c2w, c3w, c6w) replace tabpfn_v2 by tabpfn_v2_wk in the same equal-weight means.
                   Everything else identical to the once-a-season version (4 estimators, ridge_v3 features, same bets). 2025 not read.
decision rule:     none; descriptive only.
code/command:      TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_weekly_run.py <season>
status:            registered before scoring
```

```
experiment_id:     20261210-by-year-01 (addendum 2 results)
status:            2026 completed 2026-12-10; 2021-24 weekly refit not run (needs a job longer than the session; partial 2021 file deleted, nothing from it reported)
results (2026 weeks 1-13, 193 games, weekly refit vs one fit): TabPFN totals 110-83 (+9.0%, 95% [-3.7, +21.1]) vs 106-87 (+5.1%); spreads 88-98 (-9.4%) vs 91-95 (-6.3%);
                   total MAE 10.799 vs 10.809, margin MAE 10.007 vs 10.054. c1w 91-102 (-9.9%) / 92-94 (-5.4%); c2w 97-96 (-3.7%) / 90-96 (-7.3%);
                   c3w 100-93 (-0.9%) / 92-94 (-5.4%); c6w 90-103 (-10.9%) / 93-93 (-4.3%).
decision:          none; descriptive. Weekly refit changes little; TabPFN's totals result stays a single-season lead with a range that includes zero.
```

```
experiment_id:     20261210-by-year-01 (addendum 2, 2021-2024 weekly refit, GitHub Actions run 48553355708)
status:            completed 2026-12-10 (all four seasons, 1,139 games; 2025 not read)
results (totals, 2021-24 pooled, weekly vs one fit per season): TabPFN 569-557 (-2.8%) vs 568-558 (-2.9%); c1w 584-542 (-0.2%) vs c1 586-540 (+0.1%);
                   c2w 589-537 (+0.6%) vs c2 594-532 (+1.5%); c3w 568-558 (-2.9%) vs c3 574-552 (-1.9%); c6w 592-534 (+1.1%) vs c6 589-537 (+0.6%).
                   Every 95% range includes zero. Including 2026: c2w -0.0%, c6w -0.6%, TabPFN weekly -1.1%.
                   Spreads, 2021-24 pooled: TabPFN weekly -6.1%, c1w -4.4%, c2w -5.6%, c3w -3.8%, c6w -3.7% (same size as the one-fit versions).
decision:          none; descriptive. Refitting TabPFN weekly does not change the picture.
```

```
experiment_id:     20261210-shadow-tracker-01
date:              2026-12-10, requested by Will ("separate tab that paper-tracks tabpfn_v2_wk for the rest of the 2026 season for only over/unders and blend_rx3 for point spread; the rest of the models shadow tracked weekly, then at the end of the season we see the final results")
what:              Forward paper test, weeks 14-18 of 2026 (and the playoffs if the page is still refreshed). Paper-tracked: tabpfn_v2_wk on totals only, blend_rx3 (equal mean of ridge_v3 and xgb_v3 margins) on spreads only.
                   Shadow-tracked on both markets: constant_v1, elo_v1, kalman_gs_v1 (margin only), bayes_od_v1, ridge_v1/v2/v3, ridge_v3_int, xgb_v1/v2/v3, xgb_v3_huber/shallow/deep,
                   tabpfn_v2 (one fit on 2017-2024), blend_rx2, blend_rxe3, c1-c6, c1w, c2w, c3w, c6w. Every refresh, scripts/shadow_track.py saves each model's raw margin and total
                   for the games in the pricing window; the ledger uses the latest file saved at least 15 minutes before kickoff.
bets:              1 unit on the model's side of the DraftKings line recorded in the picks slate at the last refresh before kickoff (price from the slate, -110 if absent), every game,
                   no minimum edge, pushes refunded, no weather exclusion: the same rule as the 2021-26 backtest tables, so numbers are comparable. A model exactly on the line gets no bet.
read:              once, after the last game of the season, from scripts/shadow_results.py; interim numbers on the page are monitoring only. Bootstrap by week for ranges.
decision rule:     none; descriptive. Weeks 1-13 (193 games, nflverse close) were tabpfn_v2_wk 110-83 on totals and blend_rx3 97-89 on spreads, ranges that include zero; nothing here changes the picks model (ridge_v3).
caveat:            lines are DraftKings via ESPN at refresh time, not the nflverse close, so a live result will not match a backtest row exactly. 2025 is not read.
code:              src/nfl_market/models/tabpfn_model.py, scripts/shadow_track.py, scripts/shadow_results.py, "Model race" tab in scripts/build_picks_page.py
status:            registered before the first tracked game (first shadow file 2026-12-10 17:55 UTC)
```

```
experiment_id:     20261222-shadow-tracker-02 (amends 20261210-shadow-tracker-01)
date:              2026-12-22, requested by Will ("Keep the old and add the new", "Also add the tft model to the model list")
what:              two models join the shadow ledger, 31 in all: tft_v1 (scripts/shadow_tft.py) and xgb_v3_huber_35 (xgb_v3_huber on xgboost 3.5.0).
                   Every other model stays on xgboost below 3.5, so the 29 existing entries are unchanged. Paper only; ridge_v3 stays the picks model.
backtested rows:   2021-24 and 2026 weeks 1-15 for both come from the walk-forward backtest, not from numbers saved before kickoff. The page says so.
                   Live rows start with the first refresh that saves them.
inputs:            tft_v1 uses ratings built from the closing lines of games already played (never the upcoming game's line). No other tracked model does.
                   2025 not read.
results so far:    docs/results/experiments/lgbm_tft_combine.md, xgb_version_check.md
```

```
experiment_id:     20261222-teaser-tracker-01
date:              2026-12-22, approved by Will ("Yes")
what:              forward paper tracker of six-point teaser legs through 3 and 7: underdogs +1.5 to +2.5 and favorites -7.5 to -8.5 on the page's DraftKings line, moved six points.
                   Legs come from the latest slate saved at least 15 minutes before kickoff. Two-team teasers pair each week's legs in kickoff order; an odd last leg only counts as a leg.
price:             -120 for two teams, assumed (not captured). Break-even 73.9% per leg. A pushed leg refunds the teaser unless the other leg loses.
backtest:          nflverse closing lines, 545-165 (76.8%) in 2015-2024 plus 2026 weeks 1-15; 854-276 (75.6%) since 2003. The rule is Stanford Wong's and was not tuned here. 2025 not read.
read:              legs against 73.9%, running on the page; judged no earlier than the end of the 2027 season, since a few weeks give only a few dozen legs.
decision rule:     none; paper only and separate from the model's record. ridge_v3 stays the picks model.
code:              src/nfl_market/markets/teasers.py, scripts/build_picks_page.py, scripts/picks_results.py
status:            registered before the first tracked game
```

```
experiment_id:     20261222-tabpfn-open-01
date:              2026-12-22, approved by Will ("Yes")
what:              TabPFN over/unders against Pinnacle's early number and close, 2026. Full plan: preregistration_tabpfn_open.md
status:            completed 2026-12-22, both tests fail (docs/results/experiments/tabpfn_open_2026.md)
result:            6 days out: 168 total bets, line CLV +0.24 vs naive -0.30, CLV-EV -2.2% [-3.5%], 79-86-3. 24 hours out: 158 bets, +0.29 vs -0.04, -2.1% [-2.7%], 89-65-4.
decision:          no early TabPFN tracker; idea closed for 2026 data
```

```
experiment_id:     20261222-line-shop-01
date:              2026-12-22, asked by Will ("What if we line shop or take the pick on a book with a better price?")
what:              the bets of 20261222-tabpfn-open-01 re-graded at the best main line across DraftKings, FanDuel, BetMGM, Caesars and bet365. Full plan: preregistration_line_shop.md
status:            completed 2026-12-22, both tests fail (docs/results/experiments/line_shop_2026.md)
result:            shopped over/unders: 6 days out CLV-EV -2.1% [-3.4, -0.9] vs control -5.3%; 24 hours out -1.8% [-2.5, -1.1] vs -3.9%. Best of five is +0.1 points on Pinnacle. Spreads about -2.2%.
decision:          no tracker. Shopping cuts the cost of any bet by about 1.5% against DraftKings alone
```

```
experiment_id:     20261222-exchange-shop-01
date:              2026-12-22, asked by Will ("What about shopping on exchanges as well?")
what:              the same bets at the best main line across the five US books plus Kalshi and ProphetX, after taker fees, $100 minimum size. Full plan: preregistration_exchanges.md
status:            completed 2026-12-22, both tests fail (docs/results/experiments/exchange_shop_2026.md)
result:            over/unders at the best of seven venues after fees: 6 days out -1.7% [-2.9, -0.4], 24 hours out -0.7% [-1.3, -0.2]. Spreads -1.5% and -0.8%. ProphetX best price on over half of day-before bets.
decision:          no tracker. Shopping with exchanges cuts the cost of any day-before bet from about 4.6% (DraftKings alone) to about 2%
```
