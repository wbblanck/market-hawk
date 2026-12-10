# Pre-registration: three tests from the Hugging Face review (2026-12-02)

Experiment ids `20261202-qb-hier-01`, `20261202-tabpfn-01`, `20261202-smartstake-01`. Written and committed
**before** any of the three was scored. Will asked for all three on 2026-12-02 (project thread "Evaluate Hugging Face
model recommendations"). Any change after the first scored run is listed under "Deviations" with its date and reason
and is labelled post-hoc. 2025 is the locked holdout and is never read, trained on or tuned on by any of the three.

Background: every model in this repo ties within about 0.05 points of margin MAE, none adds information beyond the
close (see `docs/results/experiments/recommendations_backtest.md`, `repeat_signal.md`, `open_lines_2026.md`). The
review recommended three cheap tests. None of them is expected to find an edge; each has a kill rule so that a null
ends the line of work.

---

## A. `qb_hier_v1`: hierarchical QB rating (`20261202-qb-hier-01`)

**Question.** Does replacing the hand-set QB shrinkage in `ridge_v3` (16-game EPA per dropback with 200 pseudo-dropbacks
toward 0, a fixed -0.15 for a ruled-out starter) with a partially pooled rating add information beyond the close?

**Candidate `ridge_v3_qbh`.** `ridge_v3` with only `home_qb_epa` and `away_qb_epa` replaced. Everything else
(features, alpha selection, weekly refit, recorded weather) is identical.

**Rating (closed-form normal-normal, decayed).** For QB `q` and prediction time `T`, using only that QB's games with
`label_available_at_utc < T` (any team):

* Each game `i` gives `y_i` = QB EPA per dropback with `n_i` dropbacks, adjusted for the opponent:
  `y_i = raw_i - beta * (opp_i - mean_opp)`, where `opp_i` is the opponent's pass EPA allowed per play over its last 8
  games before game `i` (point-in-time; 0 adjustment if none) and `beta` is the dropback-weighted OLS slope of `raw`
  on `opp` over the fold's training seasons.
* Posterior mean `theta = (k0 * mu_g + B) / (k0 + A)`, with `A = sum_i rho^(m_i) n_i`, `B = sum_i rho^(m_i) n_i y_i`
  and `m_i` = the number of that QB's games played after game `i` (decay per game, no cap on the window).
* `mu_g` is the prior mean of the QB's group `g` = draft-round bucket (1, 2-3, 4-7, undrafted/unmatched) x experience
  bucket at `T` (0, 1, 2, 3+ seasons since first appearing in the play-by-play panel; a first appearance in 1999 counts
  as 3+). It is the dropback-weighted mean of `y` over training-season games of QBs in that group, shrunk to the
  overall mean with 500 dropbacks.
* **Hyperparameters `(rho, k0)`** are chosen per test season on training seasons only (complete seasons before the
  test season) from `rho` in {0.80, 0.90, 0.95, 1.00} and `k0` in {100, 200, 400, 800}, minimising the
  dropback-weighted squared error of predicting each QB game's `y` from the posterior built on his earlier games.
  This is a cross-validated predictive-loss fit of the same normal-normal model, not a marginal-likelihood fit (the
  sketch in the review said marginal likelihood; this is the tractable equivalent and is fixed now).
* The expected starter is chosen as in `features.external` (most dropbacks in the team's latest available game). When
  the existing `qb_out` flag is 1, the rating is the posterior of the first QB on the point-in-time depth chart who is not
  the starter (`data.nflverse_depth.qb_depth`, as in `backup_qb_backtest.py`), with his own group prior; no chart ->
  -0.15 as now.

**Design.** Walk-forward 2015-2024 on the step-3 fold table (weekly rolling origin, T = kickoff - 24 h), `ridge_v3` as
the baseline on the same folds. 2025 never read. The line is the nflverse `spread_line` / `total_line` (close-like,
capture time unknown), the same benchmark as `recommendations_backtest.md`.

**Primary tests, per target (margin and total):**

* P1: slope of (result - line) on (prediction - line). One-sided 95% lower bound above 0 **and** slope above
  `ridge_v3`'s slope on the same games. Bootstrap resampling season-weeks, 10,000 draws, fixed seed.
* P2: hit rate (side of the prediction vs the line) above 52.38% on games with |prediction - line| >= 1.5, one-sided
  exact binomial p < 0.05, pushes dropped.
* Holm over the two targets applied to the larger of each target's P1 and P2 p-values.

**Pass rule.** P1 and P2 both pass under Holm on at least one target, and the slope has the same sign in 2015-2019 and
2020-2024 separately. **Kill rule.** Otherwise player-rating work stops. After a pass, confirmation is forward on our
own 2026+ Pinnacle closes before the 2025 holdout is opened.

**Secondary (descriptive, no decision):** margin and total MAE and paired-bootstrap difference vs `ridge_v3`; the same
on games where a starter was out; games 2-3 after a starting-QB change (starter known before kickoff only).

---

## B. TabPFN v2 against `ridge_v3` (`20261202-tabpfn-01`)

**Question.** Does a pretrained tabular transformer predict game margin and total better than the ridge on the same
features?

**Model.** `tabpfn` package pinned to the version recorded in the results file, **v2** weights only (the
Apache-2.0-plus-attribution checkpoint; newer weights are non-commercial and are not used), CPU, fixed seed, local
inference only (never `tabpfn-client`, which uploads data). Raw features, no scaling, NaN left to the model.
`TABPFN_ALLOW_CPU_LARGE_DATASET=true` is set because training sets exceed the CPU guard.

**Features.** The `ridge_v3` feature set (`FEATURE_COLUMNS` plus EPA, QB status and weather columns) at T = kickoff - 24 h,
no line feature. Weather for predicted games is recorded weather, for both models (optimistic and equal).

**Schedule.** One fit per test season on all labelled games of earlier seasons (not weekly); predictions for the whole
test season use features built with the as-of rule (checked: features of a sample of rows are identical when built from
history truncated at their own T). The control is `ridge_v3` on the same annual schedule (its alpha chosen as in
production on an inner season split). Test seasons 2015-2024 (training rows from 2000 on; 1999 only seeds history, as in production).
2025 and 2026 never read.

**Metrics.** Primary: MAE of margin and total over all test games. Secondary: -log pmf of the integer outcome from
TabPFN's predictive distribution vs the production k1 (margin) and t (total) distributions over 2018-2024; empirical
coverage of the 80% interval; Brier score for cover/over probabilities against the line.

**Pass rule.** For each target the paired-bootstrap (games, 10,000 draws) 95% one-sided upper bound of
(TabPFN MAE - ridge MAE) is below 0, the gain is at least 0.05 points, and -log pmf is no worse than production,
with Holm over margin and total. **Kill rule.** If neither target passes, TabPFN is dropped. A pass only moves it to a
beyond-the-line test (slope and hit rate as in A) before any production use.

---

## C. SmartStake cross-check of our Pinnacle close (`20261202-smartstake-01`)

**Question.** Does an independent Pinnacle tick feed agree with the OddsPapi history our CLV depends on?

**Data.** `SmartStake/nfl-mainlines` (CC-BY-4.0): Pinnacle spread and total rows only for the games it shares with the
OddsPapi Pinnacle set (matched on kickoff time within 15 minutes and the two team nicknames). Run only in GitHub
Actions; only aggregates are published (vendor terms). Both feeds are converted to the same tick format
(`markets/ticks.py`) and use the identical locked rules: main line = most balanced devigged prices, close at kickoff
minus 15 minutes with the 24 h recency condition.

**Steps and pass rule.**

1. Close agreement. Report the shared-game count, the share of games whose close main line is identical in both feeds
   (spread and total separately), and the median and 95th percentile absolute gap in no-vig probability at the close.
   **Pass: identical line in at least 95% of shared games and median gap under 0.5 percentage points** (each market).
2. If step 1 passes, recompute `ridge_v2_open` line CLV from `open_lines_test.py` bet rows against both closes and
   report the mean difference. If it fails, the OddsPapi reconstruction is documented as unreliable for the failing
   market and its results (`open_lines_2026.md`) are annotated, not rerun.
3. Descriptive, no decision: how often DraftKings, FanDuel and BookMaker main lines match Pinnacle's within 5 and 30
   minutes after a Pinnacle move of at least 1.5 percentage points no-vig, and how often they revert.

**Limits.** 120 games, 2026 only, weeks 1-8; Circa and Betfair are not in the dataset, so close tier 2 cannot be
rebuilt. Nothing here is used to train or tune a strategy.

---

## D. TabPFN on top of ridge_v3 (`20261202-tabpfn-stack-01`)

Added 2026-12-02 after sections A to C were scored, at Will's request ("I like 1 and 2": give TabPFN the ridge's
prediction, and have it model the ridge's errors). It is a new test, written and committed before it is scored, and it
inherits the seen results of B (TabPFN alone: no edge beyond the line). 2025 and 2026 are never read.

**Question.** Does TabPFN add information beyond the line when it starts from the ridge's answer?

**Base ridge.** The production-style `ridge_v3` fit once per test season on **all** earlier labelled games (the
`ridge_v3_full_history` reference of B), alpha chosen as in production on an inner season split. Its predictions for
the training rows are out of sample by leave-one-season-out: the prediction for a row of season `s` comes from the same
ridge (same alpha) fit on all earlier-than-S games outside season `s`. Test rows only ever use the ridge fit on games
before the test season. (Training-row ridge predictions therefore use some later-in-time games than their own season, all
before the test season; this is standard out-of-fold stacking and does not touch the test rows.)

**Variants** (same TabPFN v2 settings, window and seed as B: most recent 8 seasons before each test season,
`n_estimators=4`, local CPU, features at T = kickoff - 24 h, no line feature):

* `tabpfn_stack`: TabPFN fits `y` on the `ridge_v3` features plus the base ridge's prediction of that target as one
  extra column; prediction is TabPFN's mean.
* `tabpfn_resid`: TabPFN fits `y - ridge_oof` on the `ridge_v3` features only; prediction is the base ridge's
  prediction for the test row plus TabPFN's predicted residual.

**Design.** Test seasons 2015-2024, one fit per season, margin and total fitted separately. Each (season, variant) is
its own CI job so the ten seasons run in parallel; an aggregate job scores them. Same benchmark as A and the B
follow-up: nflverse `spread_line` / `total_line`.

**Primary tests (per variant and target; 4 tests).** P1: one-sided 95% lower bound of the slope of (result - line) on
(prediction - line) above 0, season-week cluster bootstrap, 10,000 draws, fixed seed. P2: hit rate above 52.38% on
games with |prediction - line| >= 1.5, one-sided exact binomial, pushes dropped. Holm over the four tests applied to the
larger of each test's P1 and P2 p-values (family alpha 0.05).

**Pass rule.** A variant-target passes if it is significant under Holm, its slope is above the base ridge's slope on the
same games, and the slope is positive in both 2015-2019 and 2020-2024. **Kill rule.** If no variant-target passes,
stacking TabPFN on ridge_v3 is dropped, and with it TabPFN. A pass is only a lead: it goes to forward confirmation on
our own 2026+ Pinnacle closes before 2025 is opened, as in A.

**Secondary (descriptive, no decision).** MAE and paired-bootstrap difference against the base ridge.

---

## Deviations

* **2026-12-02, B (TabPFN), made before any TabPFN result was seen.** The first CI smoke run (one season, training on
  all ~6,900 earlier rows, two targets, default ensemble) had not finished after 65 minutes on a CPU runner, so the
  full ten-season run is infeasible as written. Both TabPFN and the ridge control now train on the **most recent 8
  seasons** before each test season (about 2,200 rows) and TabPFN uses `n_estimators=4`; everything else is
  unchanged. The ridge control is therefore not the production ridge (which trains on all history); a full-history
  ridge is also reported as a secondary reference. The pass rule is unchanged and is applied to the 8-season ridge
  control.
* **2026-12-02, B (TabPFN), second note.** The smoke run scored test season 2024 only (285 games) and its numbers were
  seen before the full run was started. No design choice was changed because of them. One secondary-metric bug was
  fixed afterwards: the cover/over Brier score used the negated spread as its threshold; it now uses the nflverse
  `spread_line` (expected home margin) as in `recommendations_backtest.py`. The pass rule does not use that metric.
* **2026-12-02, C (SmartStake).** The first run mapped all 120 games, but SmartStake's Pinnacle total rows produced no
  usable close (0 of 120), so the total-line encoding was inspected with aggregate diagnostics. Cause: SmartStake labels the market
  `Total Points`, not `Total`, so no total rows were loaded; the loader now reads `Total Points`. Spread closes were 91.6% identical on the first run. The script also now reports,
  when the two main lines differ, whether each feed also offered the other's line. Pass thresholds are unchanged.
* **2026-12-02, B (TabPFN), third note.** The first full ten-season run (same settings, seed 20261202) finished, but
  its result files were lost to a CI git conflict when it tried to commit them. Its log had printed the final
  pass-rule table, which was read before the rerun: margin fails the -log pmf rule, total passes all rules against the
  8-season ridge control. Nothing was changed because of that; the same job is rerun unchanged (deterministic
  seed) with the results committed more robustly, plus the predictions saved so that the pre-registered
  beyond-the-line follow-up can be run on them. The all-history ridge reference was not in the printed output.

* **2026-12-02, B (TabPFN), outcome and follow-up.** The rerun finished (10,677 s). Against the 8-season ridge control,
  total passes the pre-registered rule and margin fails the -log pmf rule. The control is weaker than production: against
  the all-history ridge the total MAE gain is 0.071 and the margin gain is about 0.004, and the 80% intervals
  under-cover (0.76 margin, 0.79 total). The pre-registered beyond-the-line follow-up
  (`scripts/experiments/tabpfn_beyond_line.py`, run once on the saved predictions, TabPFN compared with the all-history
  ridge) fails on both targets: no one-sided 95% slope bound above 0 and no hit rate above 52.38%. Per the kill rule
  TabPFN is not used in production. Results: `docs/results/experiments/tabpfn_beyond_line.md`.
* **2026-12-02, D (TabPFN on ridge_v3), outcome.** Run as written (20 parallel CI jobs, seed 20261202, finished in about
  15 minutes because these jobs predict the mean only; B's long runtime came mostly from the extra distribution
  outputs). No variant-target passes: none is Holm-significant, and the best slope lower bound is -0.019
  (`tabpfn_resid`, margin). Hit rates on picks 1.5+ points from the line are 50.3% to 50.9% on 1,537 to 1,620 picks per
  variant-target. Kill rule applies: stacking TabPFN on `ridge_v3` and TabPFN itself are dropped.
  MAE against the base ridge is within noise (-0.039 on totals for `tabpfn_stack`, the largest, with a 95% interval of
  -0.087 to 0.011). Results: `docs/results/experiments/tabpfn_stack_backtest.md`.
* **2026-12-02, descriptive addition (post-hoc, no decision).** After review, `scripts/experiments/hit_rate_counts.py`
  reports wins, losses, exact 95% intervals and -110 ROI for every pick set in A, B and D
  (`docs/results/experiments/hit_rate_counts.md`). The SmartStake verdict wording is also narrowed: it is a partial
  validation of the OddsPapi history for 120 games, and does not show the two feeds have independent upstream sources.
