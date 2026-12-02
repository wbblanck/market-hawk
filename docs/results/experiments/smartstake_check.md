# SmartStake cross-check of the OddsPapi Pinnacle close

Experiment `20261202-smartstake-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section C). Generated 2026-12-02 16:49 UTC by `scripts/experiments/smartstake_check.py` in GitHub Actions. Aggregates only: no single game's line, price or limit is published (vendor terms).

Game mapping: {"matchkeys": 120, "name_unmapped": 0, "mapped": 120}; side-B spread line convention sign +1; total side-B rule `ffill_from_A`. Pinnacle total encoding (aggregates): {"rows": 0, "sides": {}, "matchkeys_with_both_sides": 0, "shared_line_values": 0, "shared_line_values_if_B_negated": 0}

## Step 1: Pinnacle close agreement (kickoff - 15 min, locked main-line rule)

| market | shared games | both have a close | same line % | median gap pp | p95 gap pp | pass (>=95% same line, median gap < 0.5 pp) |
|---|---|---|---|---|---|---|
| spread | 120 | 119 | 91.6 | 0.0 | 0.306 | **fail** |
| total | 120 | 0 | None | None | None | **fail** |

When the two main lines differ: {"spread": {"games": 10, "oddspapi_line_also_offered_by_smartstake": 2, "smartstake_line_also_offered_by_oddspapi": 9, "median_oddspapi_distance_from_even_pp": 0.92, "median_smartstake_distance_from_even_pp": 3.4}, "total": null}. Closes missing: {"spread": {"oddspapi": 0, "smartstake": 1}, "total": {"oddspapi": 0, "smartstake": 120}}. Median line difference when lines differ: {"spread": 1.0, "total": null}.

## Step 2: ridge_v2_open line CLV against each feed's close

```
{
 "bets": 95,
 "spread": {
  "bets": 95,
  "mean_clv_oddspapi": 0.195,
  "mean_clv_smartstake": 0.158,
  "mean_diff": -0.037,
  "identical_pct": 90.5
 }
}
```

## Step 3 (descriptive): do other books follow Pinnacle moves?

Pinnacle main-line moves of at least 1.5 pp (no-vig) on a 5-minute grid over the last 6 hours before the close; 'follow' = the book's same-line fair probability moved the same way by at least half as much.

```
{
 "pinnacle_moves": 5,
 "pinnacle_reverted_within_30min": 0,
 "bookmaker": {
  "moves": 2,
  "follow5": 0,
  "follow30": 0,
  "follow5_pct": 0.0,
  "follow30_pct": 0.0
 },
 "draftkings": {
  "moves": 2,
  "follow5": 0,
  "follow30": 0,
  "follow5_pct": 0.0,
  "follow30_pct": 0.0
 },
 "fanduel": {
  "moves": 1,
  "follow5": 0,
  "follow30": 0,
  "follow5_pct": 0.0,
  "follow30_pct": 0.0
 }
}
```

