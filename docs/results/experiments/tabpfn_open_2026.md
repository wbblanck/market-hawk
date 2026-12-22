# TabPFN over/unders against Pinnacle (2026)

**Verdict: both tests fail.** Experiment `20261222-tabpfn-open-01`, rules fixed first in
[preregistration_tabpfn_open.md](../../methodology/preregistration_tabpfn_open.md). All 224 games of weeks 1-15, 4.0 million Pinnacle price records, 2025 never read.
GitHub Actions run 51094678512; aggregates only.

| id | model, bet time | bets | line moved our way | naive control | difference [one-sided 95% lower] | expected return [lower] | verdict |
|---|---|---|---|---|---|---|---|
| P1 | tabpfn_open, 6 days before | 168 | +0.24 pts | -0.30 | +0.54 [+0.40] | -2.2% [-3.5%] | **fail** |
| P2 | tabpfn_v2_wk, 24 hours before (weeks 1-13) | 158 | +0.29 pts | -0.04 | +0.34 [+0.21] | -2.1% [-2.7%] | **fail** |

Passing needed both lower bounds above zero. The first is: TabPFN's side does beat the naive control on line movement. The second is not: the movement is
too small to cover Pinnacle's margin. "Expected return" is per bet at the Pinnacle price taken, if the closing line is right.

## All bets, 1+ point from the line
| when | market | model | record | return | line moved our way | expected return |
|---|---|---|---|---|---|---|
| 6 days | over/unders | tabpfn_open | 79-86-3 | -7.6% | +0.24 | -2.2% |
| 6 days | over/unders | ridge_v2_open | 88-86-4 | -2.5% | +0.11 | -3.0% |
| 6 days | over/unders | naive | 92-92-4 | -3.5% | -0.30 | -5.3% |
| 6 days | spreads | tabpfn_open | 81-87-6 | -6.0% | +0.15 | -1.9% |
| 6 days | spreads | ridge_v2_open | 89-82-7 | +1.0% | +0.16 | -2.1% |
| 6 days | spreads | naive | 84-96-6 | -9.1% | +0.17 | -1.8% |
| 24 hours | over/unders | tabpfn_v2_wk | 89-65-4 | +10.8% | +0.29 | -2.1% |
| 24 hours | over/unders | naive | 83-81-4 | -2.6% | -0.04 | -4.0% |
| 24 hours | spreads | tabpfn_v2_wk | 70-74-7 | -5.6% | +0.12 | -2.3% |
| 24 hours | spreads | naive | 72-86-7 | -11.4% | +0.09 | -2.5% |

## Reading it
- The 135-89 record against AusSportsBetting openers does not survive. Using only what was known six days out, TabPFN went 79-86-3 on over/unders. Three things differ
  (information, line source and the 1-point minimum), so the gap is not all from hindsight.
- The day-before 89-65-4 record comes from the same games that made TabPFN look good this season, so it is not new evidence. The line movement behind it points to a small loss, not a profit.
- On spreads TabPFN is no better than the naive control.
- As registered: no early TabPFN tracker is built and the idea is closed for 2026 data. The picks page's existing weekly TabPFN tracker is unaffected.

OddsPapi: 3 paid lookups (42 to 45 of 250 used).
