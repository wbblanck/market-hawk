# Learned blend weights vs equal weights

Experiment `20261210-learned-weights-01` (rule frozen in `docs/methodology/experiment_log.md` before scoring). 2018-2024, 1,942 games. Weights use only earlier games. Components: ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow, tabpfn_v2. WS = refit each season on all earlier seasons; WR = refit each season on the previous 3 seasons; WW = refit before every week on every earlier game; EQ = equal weights. Bet = side of the nflverse closing total or spread, 1 unit; 52.4% breaks even. Components were chosen because they scored well, so all rows are optimistic.

Closing line's average miss on these games: total 10.416, spread 9.852.

| model | total miss | gap to line | side win % | profit per bet | 95% range | spread miss | gap to line | side win % | profit per bet | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| EQ | 10.542 | +0.126 | 52.6 | +1.8% | -2.3 to +5.9 | 10.166 | +0.314 | 50.4 | -2.5% | -6.8 to +1.7 |
| WR | 10.545 | +0.129 | 51.3 | -0.7% | -4.7 to +3.4 | 10.148 | +0.296 | 50.9 | -1.6% | -5.8 to +2.5 |
| WS | 10.550 | +0.134 | 51.4 | -0.5% | -4.7 to +3.6 | 10.155 | +0.303 | 50.8 | -1.8% | -6.0 to +2.2 |
| WW | 10.551 | +0.135 | 51.2 | -0.8% | -4.9 to +3.3 | 10.152 | +0.300 | 50.9 | -1.5% | -5.6 to +2.2 |
| ridge_v3 | 10.570 | +0.154 | 51.0 | -1.2% | -5.3 to +3.0 | 10.162 | +0.310 | 50.4 | -2.5% | -6.3 to +1.5 |

## Paired difference in total miss (candidate minus reference; negative = candidate closer)

| candidate | reference | diff | 95% range | 99% range | seasons better | margin diff |
|---|---|---|---|---|---|---|
| WS | ridge_v3 | -0.020 | -0.072 to +0.029 | -0.085 to +0.044 | 5/7 | -0.007 |
| WS | EQ | +0.009 | -0.027 to +0.042 | -0.038 to +0.054 | 1/7 | -0.011 |
| WW | ridge_v3 | -0.019 | -0.068 to +0.029 | -0.080 to +0.041 | 5/7 | -0.010 |
| WW | EQ | +0.010 | -0.023 to +0.041 | -0.034 to +0.052 | 1/7 | -0.014 |
| WR | ridge_v3 | -0.025 | -0.073 to +0.019 | -0.086 to +0.033 | 5/7 | -0.014 |
| WR | EQ | +0.004 | -0.030 to +0.037 | -0.041 to +0.046 | 2/7 | -0.018 |
| EQ | ridge_v3 | -0.028 | -0.087 to +0.028 | -0.099 to +0.046 | 6/7 | +0.004 |

## Weights over time (ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow)

| fit | season | week | ridge_v3 | xgb_v3 | xgb_v3_huber | xgb_v3_shallow | tabpfn_v2 |
|---|---|---|---|---|---|---|
| WS | 2018 |  | 0.15 | 0.00 | 0.00 | 0.00 | 0.85 |
| WR | 2018 |  | 0.15 | 0.00 | 0.00 | 0.00 | 0.85 |
| WW | 2018 | 1 | 0.15 | 0.00 | 0.00 | 0.00 | 0.85 |
| WW | 2018 | 8 | 0.19 | 0.00 | 0.00 | 0.00 | 0.81 |
| WW | 2018 | 17 | 0.22 | 0.00 | 0.00 | 0.00 | 0.78 |
| WS | 2019 |  | 0.25 | 0.00 | 0.00 | 0.00 | 0.75 |
| WR | 2019 |  | 0.32 | 0.00 | 0.00 | 0.00 | 0.68 |
| WW | 2019 | 1 | 0.25 | 0.00 | 0.00 | 0.00 | 0.75 |
| WW | 2019 | 8 | 0.25 | 0.00 | 0.07 | 0.00 | 0.69 |
| WW | 2019 | 17 | 0.31 | 0.00 | 0.08 | 0.01 | 0.61 |
| WS | 2020 |  | 0.34 | 0.00 | 0.05 | 0.00 | 0.60 |
| WR | 2020 |  | 0.55 | 0.00 | 0.07 | 0.00 | 0.38 |
| WW | 2020 | 1 | 0.34 | 0.00 | 0.05 | 0.00 | 0.60 |
| WW | 2020 | 8 | 0.44 | 0.00 | 0.00 | 0.03 | 0.53 |
| WW | 2020 | 17 | 0.47 | 0.00 | 0.00 | 0.19 | 0.34 |
| WS | 2021 |  | 0.53 | 0.00 | 0.00 | 0.18 | 0.29 |
| WR | 2021 |  | 0.59 | 0.00 | 0.00 | 0.41 | 0.00 |
| WW | 2021 | 1 | 0.53 | 0.00 | 0.00 | 0.18 | 0.29 |
| WW | 2021 | 8 | 0.51 | 0.00 | 0.00 | 0.28 | 0.21 |
| WW | 2021 | 17 | 0.44 | 0.00 | 0.00 | 0.36 | 0.21 |
| WS | 2022 |  | 0.45 | 0.00 | 0.00 | 0.31 | 0.24 |
| WR | 2022 |  | 0.41 | 0.00 | 0.00 | 0.59 | 0.00 |
| WW | 2022 | 1 | 0.45 | 0.00 | 0.00 | 0.31 | 0.24 |
| WW | 2022 | 8 | 0.48 | 0.00 | 0.00 | 0.31 | 0.21 |
| WW | 2022 | 17 | 0.50 | 0.00 | 0.00 | 0.34 | 0.15 |
| WS | 2023 |  | 0.49 | 0.00 | 0.00 | 0.34 | 0.18 |
| WR | 2023 |  | 0.40 | 0.00 | 0.00 | 0.60 | 0.00 |
| WW | 2023 | 1 | 0.49 | 0.00 | 0.00 | 0.34 | 0.18 |
| WW | 2023 | 8 | 0.48 | 0.00 | 0.00 | 0.33 | 0.20 |
| WW | 2023 | 17 | 0.44 | 0.00 | 0.00 | 0.32 | 0.25 |
| WS | 2024 |  | 0.45 | 0.00 | 0.00 | 0.28 | 0.27 |
| WR | 2024 |  | 0.19 | 0.00 | 0.13 | 0.40 | 0.28 |
| WW | 2024 | 1 | 0.45 | 0.00 | 0.00 | 0.28 | 0.27 |
| WW | 2024 | 8 | 0.42 | 0.00 | 0.00 | 0.32 | 0.25 |
| WW | 2024 | 17 | 0.41 | 0.00 | 0.00 | 0.31 | 0.28 |
