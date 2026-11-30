# Opening-line test against the Pinnacle close (2026)

Experiment `20261130-open-lines-01`, pre-registered in [preregistration_open_lines.md](../../methodology/preregistration_open_lines.md) before any 2026 Pinnacle history was read. Generated 2026-11-30 03:40 UTC by `scripts/experiments/open_lines_test.py` in GitHub Actions. Aggregates only: no single game's line, price or limit is published (vendor terms).

Games scored: 177 settled 2026 games with Pinnacle history (weeks 1-12). 2025 holdout: not read.

## Verdict

| id | market | bets | model line CLV | naive line CLV | model - naive [one-sided 95% lower] | CLV-EV % [one-sided 95% lower] | beat / worse than close % | Holm threshold | family p | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | total | 140 | 0.01 | -0.38 | 0.39 [0.22] | -3.52 [-5.11] | 42 / 41 | 0.050 | 1.0000 | **fail** |
| P2 | spread | 140 | 0.17 | 0.13 | 0.04 [-0.17] | -1.92 [-3.39] | 47 / 31 | 0.025 | 0.9867 | **fail** |

Pass rule: both one-sided 95% lower bounds above 0 (Holm over P1/P2), at least 60 bets. Line CLV in points, positive = beat the close. CLV-EV = expected return per unit at the price taken, if the close is right.

## Results by predictor (descriptive)

| market | predictor | bets | W-L-P | ROI% at bet price | line CLV | CLV-EV% | median hrs before KO | median limit at bet | key-number spreads |
|---|---|---|---|---|---|---|---|---|---|
| spread | naive | 143 | 60-77-6 | -14.20 | 0.13 | -2.07 | 144.00 | 4089.00 | 44 |
| spread | ridge_v2_open | 140 | 67-66-7 | -1.84 | 0.17 | -1.92 | 144.00 | 4054.00 | 46 |
| total | naive | 144 | 68-72-4 | -6.14 | -0.38 | -5.73 | 144.00 | 2408.00 | 0 |
| total | ridge_v2_open | 140 | 67-69-4 | -4.92 | 0.01 | -3.52 | 144.00 | 2408.00 | 0 |

## Timing, closes and limits

| market | games | open_found | median_open_hours | close_missing | median_close_limit |
|---|---|---|---|---|---|
| spread | 177 | 177 | 160.8 | 0 | 78781.0 |
| total | 177 | 177 | 160.8 | 0 | 16216.0 |

Spread orientation check: {'handicap_is_p1': {'True': {'agree': np.float64(0.989), 'n': 177}, 'False': {'agree': np.float64(0.011), 'n': 177}}, 'chosen': True, 'passes': np.True_}

Reconstructed vs captured Pinnacle closes (games both cover): {'pairs': 30, 'exact_pct': np.float64(53.3), 'within_half_pct': np.float64(93.3), 'by_market': {'spread': {'count': 15, 'mean': 0.3}, 'total': {'count': 15, 'mean': 0.3}}}

