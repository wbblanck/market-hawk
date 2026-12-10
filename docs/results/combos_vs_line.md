# Combinations of the best models against the closing line
Experiment `20261210-combos-01` (list and rule frozen in `docs/methodology/experiment_log.md` before scoring). Equal-weight means of the best single models, 2015-2024, 2,743 games. TabPFN v2 is fit once per season, not weekly (PR 25). The components were chosen because they scored well on these games, so every combination is optimistic. Bet = the combination's side of the nflverse closing total or spread, 1 unit at the closing price; 52.4% breaks even.
Components: c1 = ridge_v3 + xgb_v3 + tabpfn_v2; c2 = xgb_v3 + tabpfn_v2; c3 = ridge_v3 + tabpfn_v2; c4 = xgb_v3 + xgb_v3_huber + xgb_v3_shallow; c5 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow; c6 = ridge_v3 + xgb_v3 + xgb_v3_huber + xgb_v3_shallow + tabpfn_v2
Closing line's average miss on these games: total 10.444, spread 9.821.

| model | total miss | gap to line | side win % | profit per bet | 95% range | spread miss | gap to line | side win % | profit per bet | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| c6 | 10.588 | +0.144 | 51.5 | -0.0% | -3.7 to +3.3 | 10.115 | +0.293 | 50.9 | -1.1% | -4.7 to +2.4 |
| c1 | 10.589 | +0.145 | 51.2 | -0.8% | -4.3 to +2.7 | 10.112 | +0.291 | 51.0 | -1.0% | -4.5 to +2.6 |
| c2 | 10.592 | +0.148 | 51.9 | +0.6% | -3.0 to +4.1 | 10.129 | +0.308 | 50.2 | -2.5% | -6.1 to +1.1 |
| c3 | 10.594 | +0.150 | 50.6 | -1.7% | -5.3 to +1.7 | 10.110 | +0.288 | 50.7 | -1.5% | -4.8 to +1.9 |
| c5 | 10.600 | +0.156 | 51.4 | -0.3% | -4.1 to +3.2 | 10.116 | +0.295 | 50.6 | -1.7% | -5.3 to +1.7 |
| blend_rx3 | 10.607 | +0.163 | 50.8 | -1.4% | -5.1 to +2.1 | 10.112 | +0.291 | 51.1 | -0.9% | -4.3 to +2.4 |
| c4 | 10.612 | +0.168 | 51.7 | +0.3% | -3.6 to +3.9 | 10.133 | +0.312 | 50.4 | -2.1% | -5.6 to +1.4 |
| tabpfn_v2 * | 10.617 | +0.173 | 50.8 | -1.3% | -4.5 to +1.9 | 10.136 | +0.314 | 49.9 | -3.0% | -6.6 to +0.5 |
| xgb_v3 | 10.626 | +0.182 | 51.7 | +0.3% | -3.6 to +4.0 | 10.143 | +0.322 | 50.2 | -2.6% | -6.1 to +0.9 |
| ridge_v3 | 10.631 | +0.187 | 50.3 | -2.4% | -5.7 to +1.0 | 10.119 | +0.297 | 50.7 | -1.5% | -4.5 to +1.6 |

## Paired difference in total miss (candidate minus reference; negative = candidate closer)
| candidate | reference | total miss diff | 95% range | 99% range | seasons better | margin miss diff |
|---|---|---|---|---|---|---|
| c1 | ridge_v3 | -0.042 | -0.080 to -0.005 | -0.088 to +0.010 | 7/10 | -0.007 |
| c1 | blend_rx3 | -0.018 | -0.039 to +0.004 | -0.045 to +0.009 | 8/10 | +0.000 |
| c2 | ridge_v3 | -0.040 | -0.094 to +0.015 | -0.109 to +0.036 | 7/10 | +0.011 |
| c2 | blend_rx3 | -0.015 | -0.050 to +0.022 | -0.059 to +0.031 | 7/10 | +0.017 |
| c3 | ridge_v3 | -0.037 | -0.073 to +0.000 | -0.082 to +0.011 | 9/10 | -0.009 |
| c3 | blend_rx3 | -0.012 | -0.048 to +0.023 | -0.057 to +0.035 | 6/10 | -0.002 |
| c4 | ridge_v3 | -0.019 | -0.078 to +0.041 | -0.103 to +0.058 | 7/10 | +0.015 |
| c4 | blend_rx3 | +0.005 | -0.026 to +0.037 | -0.038 to +0.045 | 7/10 | +0.022 |
| c5 | ridge_v3 | -0.031 | -0.076 to +0.015 | -0.095 to +0.027 | 7/10 | -0.003 |
| c5 | blend_rx3 | -0.007 | -0.024 to +0.010 | -0.030 to +0.015 | 7/10 | +0.004 |
| c6 | ridge_v3 | -0.043 | -0.087 to +0.001 | -0.105 to +0.014 | 8/10 | -0.004 |
| c6 | blend_rx3 | -0.019 | -0.037 to +0.001 | -0.042 to +0.006 | 9/10 | +0.003 |
