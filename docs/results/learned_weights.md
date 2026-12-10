# Learned blend weights vs equal weights

Experiment `20261210-learned-weights-01` (rule frozen in `docs/methodology/experiment_log.md` before scoring). 2018-2024, 1,942 games. Weights use only earlier games. Components: ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow. WS = refit each season on all earlier seasons; WR = refit each season on the previous 3 seasons; WW = refit before every week on every earlier game; EQ = equal weights. Bet = side of the nflverse closing total or spread, 1 unit; 52.4% breaks even. Components were chosen because they scored well, so all rows are optimistic.

Closing line's average miss on these games: total 10.416, spread 9.852.

| model | total miss | gap to line | side win % | profit per bet | 95% range | spread miss | gap to line | side win % | profit per bet | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| EQ | 10.548 | +0.132 | 52.2 | +1.0% | -3.4 to +5.1 | 10.170 | +0.318 | 49.9 | -3.5% | -7.5 to +0.5 |
| WS | 10.558 | +0.142 | 51.7 | +0.1% | -4.0 to +4.3 | 10.153 | +0.301 | 49.7 | -3.8% | -7.5 to +0.0 |
| WR | 10.559 | +0.143 | 51.8 | +0.4% | -3.7 to +4.5 | 10.150 | +0.298 | 49.7 | -3.8% | -7.7 to +0.1 |
| WW | 10.560 | +0.143 | 51.8 | +0.2% | -4.0 to +4.2 | 10.151 | +0.299 | 50.2 | -2.9% | -6.7 to +0.9 |
| ridge_v3 | 10.570 | +0.154 | 51.0 | -1.2% | -5.3 to +3.0 | 10.162 | +0.310 | 50.4 | -2.5% | -6.3 to +1.5 |

## Paired difference in total miss (candidate minus reference; negative = candidate closer)

| candidate | reference | diff | 95% range | 99% range | seasons better | margin diff |
|---|---|---|---|---|---|---|
| WS | ridge_v3 | -0.012 | -0.037 to +0.013 | -0.045 to +0.020 | 5/7 | -0.009 |
| WS | EQ | +0.010 | -0.025 to +0.043 | -0.037 to +0.053 | 1/7 | -0.017 |
| WW | ridge_v3 | -0.010 | -0.037 to +0.017 | -0.045 to +0.025 | 5/7 | -0.011 |
| WW | EQ | +0.011 | -0.021 to +0.044 | -0.035 to +0.052 | 1/7 | -0.019 |
| WR | ridge_v3 | -0.011 | -0.040 to +0.018 | -0.049 to +0.026 | 5/7 | -0.012 |
| WR | EQ | +0.010 | -0.024 to +0.045 | -0.036 to +0.055 | 1/7 | -0.020 |
| EQ | ridge_v3 | -0.021 | -0.079 to +0.034 | -0.090 to +0.052 | 5/7 | +0.008 |

## Weights over time (ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow)

| fit | season | week | ridge_v3 | xgb_v3 | xgb_v3_huber | xgb_v3_shallow |
|---|---|---|---|---|---|---|
| WS | 2018 |  | 0.77 | 0.00 | 0.23 | 0.00 |
| WR | 2018 |  | 0.77 | 0.00 | 0.23 | 0.00 |
| WW | 2018 | 1 | 0.77 | 0.00 | 0.23 | 0.00 |
| WW | 2018 | 8 | 0.83 | 0.00 | 0.00 | 0.17 |
| WW | 2018 | 17 | 0.81 | 0.00 | 0.04 | 0.15 |
| WS | 2019 |  | 0.76 | 0.00 | 0.11 | 0.13 |
| WR | 2019 |  | 0.83 | 0.00 | 0.17 | 0.00 |
| WW | 2019 | 1 | 0.76 | 0.00 | 0.11 | 0.13 |
| WW | 2019 | 8 | 0.68 | 0.00 | 0.27 | 0.05 |
| WW | 2019 | 17 | 0.64 | 0.00 | 0.11 | 0.25 |
| WS | 2020 |  | 0.68 | 0.00 | 0.12 | 0.20 |
| WR | 2020 |  | 0.78 | 0.00 | 0.22 | 0.00 |
| WW | 2020 | 1 | 0.68 | 0.00 | 0.12 | 0.20 |
| WW | 2020 | 8 | 0.72 | 0.00 | 0.00 | 0.28 |
| WW | 2020 | 17 | 0.64 | 0.00 | 0.00 | 0.36 |
| WS | 2021 |  | 0.67 | 0.00 | 0.00 | 0.33 |
| WR | 2021 |  | 0.59 | 0.00 | 0.00 | 0.41 |
| WW | 2021 | 1 | 0.67 | 0.00 | 0.00 | 0.33 |
| WW | 2021 | 8 | 0.62 | 0.00 | 0.00 | 0.38 |
| WW | 2021 | 17 | 0.54 | 0.00 | 0.00 | 0.46 |
| WS | 2022 |  | 0.58 | 0.00 | 0.00 | 0.42 |
| WR | 2022 |  | 0.41 | 0.00 | 0.00 | 0.59 |
| WW | 2022 | 1 | 0.58 | 0.00 | 0.00 | 0.42 |
| WW | 2022 | 8 | 0.59 | 0.00 | 0.00 | 0.41 |
| WW | 2022 | 17 | 0.58 | 0.00 | 0.00 | 0.42 |
| WS | 2023 |  | 0.58 | 0.00 | 0.00 | 0.42 |
| WR | 2023 |  | 0.40 | 0.00 | 0.00 | 0.60 |
| WW | 2023 | 1 | 0.58 | 0.00 | 0.00 | 0.42 |
| WW | 2023 | 8 | 0.58 | 0.00 | 0.00 | 0.42 |
| WW | 2023 | 17 | 0.57 | 0.00 | 0.00 | 0.43 |
| WS | 2024 |  | 0.60 | 0.00 | 0.00 | 0.40 |
| WR | 2024 |  | 0.38 | 0.00 | 0.01 | 0.60 |
| WW | 2024 | 1 | 0.60 | 0.00 | 0.00 | 0.40 |
| WW | 2024 | 8 | 0.56 | 0.00 | 0.00 | 0.44 |
| WW | 2024 | 17 | 0.56 | 0.00 | 0.00 | 0.44 |
