# Combinations of the best models against the closing line
Experiment `20261210-combos-01` (list and rule frozen in `docs/methodology/experiment_log.md` before scoring). Equal-weight means of the best single models, 2021-2024, 1,139 games (re-slice requested after the 2015-2024 results were seen, so descriptive only). TabPFN v2 is fit once per season, not weekly (PR 25). The components were chosen because they scored well on these games, so every combination is optimistic. Bet = the combination's side of the nflverse closing total or spread, 1 unit at the closing price; 52.4% breaks even.
Components: c1 = ridge_v3 + xgb_v3 + tabpfn_v2; c2 = xgb_v3 + tabpfn_v2; c3 = ridge_v3 + tabpfn_v2; c4 = xgb_v3 + xgb_v3_huber + xgb_v3_shallow; c5 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow; c6 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow + tabpfn_v2
Closing line's average miss on these games: total 10.285, spread 9.785.

| model | total miss | gap to line | side win % | profit per bet | 95% range | spread miss | gap to line | side win % | profit per bet | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| c6 | 10.404 | +0.119 | 52.3 | +0.6% | -4.4 to +5.6 | 10.124 | +0.339 | 49.8 | -3.9% | -8.8 to +1.1 |
| c5 | 10.406 | +0.120 | 52.2 | +0.5% | -4.6 to +5.4 | 10.122 | +0.337 | 49.5 | -4.4% | -9.4 to +0.2 |
| c4 | 10.410 | +0.124 | 52.5 | +1.0% | -4.4 to +6.1 | 10.127 | +0.342 | 49.0 | -5.4% | -10.3 to -0.7 |
| c1 | 10.417 | +0.132 | 52.0 | +0.1% | -5.4 to +5.6 | 10.131 | +0.345 | 49.9 | -3.7% | -8.8 to +1.4 |
| blend_rx3 | 10.419 | +0.134 | 51.7 | -0.6% | -5.8 to +4.6 | 10.129 | +0.344 | 49.9 | -3.8% | -8.7 to +1.2 |
| c2 | 10.422 | +0.137 | 52.8 | +1.5% | -3.8 to +6.9 | 10.137 | +0.352 | 49.1 | -5.2% | -10.2 to -0.3 |
| xgb_v3 | 10.428 | +0.143 | 52.6 | +1.1% | -4.1 to +6.4 | 10.135 | +0.350 | 49.0 | -5.5% | -10.3 to -0.3 |
| c3 | 10.432 | +0.147 | 51.0 | -1.9% | -7.5 to +3.6 | 10.138 | +0.352 | 49.1 | -5.3% | -10.5 to -0.5 |
| ridge_v3 | 10.441 | +0.155 | 50.3 | -3.3% | -8.4 to +2.1 | 10.153 | +0.368 | 49.5 | -4.5% | -9.3 to +0.1 |
| tabpfn_v2 * | 10.478 | +0.193 | 50.4 | -2.9% | -8.1 to +2.4 | 10.159 | +0.373 | 48.5 | -6.2% | -11.0 to -1.5 |

## Paired difference in total miss (candidate minus reference; negative = candidate closer)
| candidate | reference | total miss diff | 95% range | 99% range | seasons better | margin miss diff |
|---|---|---|---|---|---|---|
| c1 | ridge_v3 | -0.024 | -0.080 to +0.034 | -0.098 to +0.050 | 3/4 | -0.023 |
| c1 | blend_rx3 | -0.002 | -0.039 to +0.036 | -0.050 to +0.048 | 2/4 | +0.002 |
| c2 | ridge_v3 | -0.018 | -0.102 to +0.067 | -0.129 to +0.089 | 3/4 | -0.016 |
| c2 | blend_rx3 | +0.003 | -0.057 to +0.063 | -0.074 to +0.081 | 2/4 | +0.008 |
| c3 | ridge_v3 | -0.009 | -0.069 to +0.055 | -0.088 to +0.072 | 3/4 | -0.015 |
| c3 | blend_rx3 | +0.013 | -0.047 to +0.075 | -0.065 to +0.095 | 2/4 | +0.009 |
| c4 | ridge_v3 | -0.031 | -0.110 to +0.048 | -0.141 to +0.075 | 3/4 | -0.026 |
| c4 | blend_rx3 | -0.010 | -0.049 to +0.031 | -0.064 to +0.041 | 4/4 | -0.002 |
| c5 | ridge_v3 | -0.035 | -0.094 to +0.025 | -0.118 to +0.043 | 3/4 | -0.031 |
| c5 | blend_rx3 | -0.014 | -0.035 to +0.008 | -0.042 to +0.014 | 3/4 | -0.007 |
| c6 | ridge_v3 | -0.037 | -0.096 to +0.024 | -0.116 to +0.041 | 4/4 | -0.029 |
| c6 | blend_rx3 | -0.015 | -0.043 to +0.012 | -0.049 to +0.021 | 4/4 | -0.005 |
