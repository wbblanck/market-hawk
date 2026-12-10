# SmartStake cross-check of the OddsPapi Pinnacle close

Experiment `20261202-smartstake-01`, pre-registered in [preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section C). Generated 2026-12-02 17:10 UTC by `scripts/experiments/smartstake_check.py` in GitHub Actions. Aggregates only: no single game's line, price or limit is published (vendor terms).

Game mapping: {"matchkeys": 120, "name_unmapped": 0, "mapped": 120}; side-B spread line convention sign +1; total side-B rule `same`. Pinnacle total encoding (aggregates): {"rows": 796992, "sides": {"B": 398572, "A": 398420}, "line_A": {"nan": 0, "zero": 0, "neg": 0, "min": 29.5, "max": 62.5, "half_integer_share": 0.588}, "line_B": {"nan": 0, "zero": 0, "neg": 0, "min": 29.5, "max": 62.5, "half_integer_share": 0.588}, "matchkeys_with_both_sides": 120, "shared_line_values": 2213, "shared_line_values_if_B_negated": 0}

## Step 1: Pinnacle close agreement (kickoff - 15 min, locked main-line rule)

| market | shared games | both have a close | same line % | median gap pp | p95 gap pp | pass (>=95% same line, median gap < 0.5 pp) |
|---|---|---|---|---|---|---|
| spread | 120 | 119 | 91.6 | 0.0 | 0.306 | **fail** |
| total | 120 | 119 | 86.6 | 0.0 | 0.006 | **fail** |

When the two main lines differ: {"spread": {"games": 10, "oddspapi_line_also_offered_by_smartstake": 2, "smartstake_line_also_offered_by_oddspapi": 9, "median_oddspapi_distance_from_even_pp": 0.92, "median_smartstake_distance_from_even_pp": 3.4}, "total": {"games": 16, "oddspapi_line_also_offered_by_smartstake": 2, "smartstake_line_also_offered_by_oddspapi": 16, "median_oddspapi_distance_from_even_pp": 0.23, "median_smartstake_distance_from_even_pp": 2.57}}. Closes missing: {"spread": {"oddspapi": 0, "smartstake": 1}, "total": {"oddspapi": 0, "smartstake": 1}}. Median line difference when lines differ: {"spread": 1.0, "total": 0.5}.

## Step 2: ridge_v2_open line CLV against each feed's close

```
{
 "bets": 190,
 "spread": {
  "bets": 95,
  "mean_clv_oddspapi": 0.195,
  "mean_clv_smartstake": 0.158,
  "mean_diff": -0.037,
  "identical_pct": 90.5
 },
 "total": {
  "bets": 95,
  "mean_clv_oddspapi": 0.026,
  "mean_clv_smartstake": 0.021,
  "mean_diff": -0.005,
  "identical_pct": 85.3
 }
}
```

## Step 3 (descriptive): do other books follow Pinnacle moves?

Pinnacle main-line moves of at least 1.5 pp (no-vig) on a 5-minute grid over the last 6 hours before the close; 'follow' = the book's same-line fair probability moved the same way by at least half as much.

```
{
 "pinnacle_moves": 8,
 "pinnacle_reverted_within_30min": 0,
 "bookmaker": {
  "moves": 3,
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

