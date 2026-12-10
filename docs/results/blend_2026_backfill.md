# Blend backfill on the 2026 games already played

Experiment `20261210-blend-2026-backfill-01` (plan frozen in `docs/methodology/experiment_log.md` before the first run).
Descriptive only; research, paper only. 193 final games, weeks 1-13 of 2026. Each model was refit week by week on
1999-2024 plus the completed 2026 games, and test games used the archived day-ahead forecast (stadium weather over
kickoff to +3 hours). Predictions are un-anchored and compared with the nflverse closing total and prices.
Code: `scripts/experiments/blend_2026_backfill.py` and `blend_2026_backfill_report.py`.

## Average miss on the game total (points, lower is better)

| model | average miss |
|---|---|
| nflverse closing total | 10.516 |
| xgb_v3 | 11.121 |
| blend (ridge_v3 + xgb_v3) | 11.141 |
| ridge_v3 | 11.251 |

| comparison | difference [95% interval, bootstrap by week] | weeks better |
|---|---|---|
| blend minus ridge_v3 | -0.110 [-0.264, +0.022] | 10 of 13 |
| xgb_v3 minus ridge_v3 | -0.130 [-0.363, +0.079] | 10 of 13 |
| ridge_v3 minus closing total | +0.735 [+0.322, +1.129] | |
| blend minus closing total | +0.625 [+0.238, +0.972] | |

The blend is a little closer to the final total than ridge_v3, the same direction as the 2015-2024 backtest
(-0.024), but the interval includes zero. Both are clearly behind the closing total.

## Paper totals at the closing price (1 unit, the model's side)

| model | rule | bets | record | units | ROI |
|---|---|---|---|---|---|
| ridge_v3 | every game | 193 | 91-102 | -19.00 | -9.8% |
| blend | every game | 193 | 88-105 | -24.74 | -12.8% |
| ridge_v3 | 1+ point from the line | 147 | 70-77 | -13.12 | -8.9% |
| blend | 1+ point from the line | 145 | 67-78 | -16.77 | -11.6% |
| ridge_v3 | 2+ points | 109 | 48-61 | -17.19 | -15.8% |
| blend | 2+ points | 110 | 52-58 | -10.46 | -9.5% |

No rule is profitable for either model, and the blend is not better as a bettor.

## Limits

- 193 games; the paired standard deviation here was 1.06, so the standard error is about 0.076. A 0.024 gap cannot be
  resolved at this size, and the plan said 0.065, which used the backtest's 0.90.
- Closing prices come from nflverse (capture time unknown), not from our own DraftKings captures.
- Weeks 14 onward are not included; the forward tracker covers them once it is merged.
