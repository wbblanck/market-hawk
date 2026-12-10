# Pre-registration: forward test of the ridge_v3 + xgb_v3 totals blend

Written 2026-12-10, before the first tracked game. Requested by Will (2026-12-10): ridge_v3 stays the pricing model;
the equal-weight blend of ridge_v3 and xgb_v3 is tracked separately for totals only. Research and paper only.

**Why.** Backtest 2015-2024 (experiment 20261209-totals-models-01): blend total MAE 10.607 vs ridge_v3 10.631,
difference -0.024 [95% -0.056, +0.006], 6/10 seasons. It did not meet the pre-registered keep rule. As bets on
2021-2024 it was not different from ridge_v3 (docs/results/blend_bets_backtest.md).

**What is recorded.** Every refresh, for each game more than 15 minutes from kickoff, the page stores the raw
(un-anchored) ridge_v3 total, the raw blend total (mean of ridge_v3 and xgb_v3, both with the stadium forecast) and the
market total. The ledger keeps the latest slate saved at least 15 minutes before kickoff, as for the real bets.
Nothing about the model's own bets, anchoring or staking changes.

**Primary comparison.** Average absolute miss on the game total, blend vs ridge_v3, paired by game, bootstrap by
week. Secondary: 1-unit paper totals at the DraftKings price on each model's side when its raw total is 1 or more
points from the market total (blend bets and ridge_v3 control bets, separately).

**When to read.** Once, after the final game of week 18. If fewer than 150 games are tracked, the test continues into
2027 and is read once after week 18 of 2027. Interim numbers on the picks page are monitoring only.

**Power, stated up front.** In the 2015-2024 walk-forward (2,743 games) the per-game standard deviation of the paired
miss difference (blend minus ridge_v3) is 0.90 points, so the standard error is 0.12 with 60 games and 0.06 with 200.
The backtest's 0.024 gap therefore cannot be confirmed or rejected with weeks 15-18 alone. This test can only catch a
large failure or a large gain. It does not settle whether to adopt the blend.

**Decision rule.** Do not switch totals to the blend on forward data unless the 95% interval of
(blend miss minus ridge_v3 miss) is below 0 at the read. Will may still choose to adopt it on the backtest evidence;
that would be a recorded judgment, not a result of this test. The 2025 holdout stays closed.
