# Research: bet the under when the bad-weather rule flags a game (2018-2024)

Generated 2026-11-29 by `python scripts/experiments/weather_under_rule.py`. Research only; production unchanged.
Flag = Open-Meteo day-ahead forecast (`jma_gsm`, issued 24-47 h ahead) wind >= 15 mph or rain/snow >= 1 mm,
outdoor games. Line = nflverse `total_line` (close-like, exact capture time unknown). Bets at -110 (break-even
52.4%). The 2025 holdout season was not read. The forecast archive starts 2018-09.

| games | bets | under W-L-P | under hit % | 95% CI | units | ROI % | ROI 95% CI | line - actual |
|---|---|---|---|---|---|---|---|---|
| flagged (first 3 h) | 212 | 129-82-1 | 61.100 | 54.4-67.5 | 35.300 | 16.600 | 4.0 to 28.8 | 2.350 |
|   rain/snow (first 3 h) | 138 | 85-52-1 | 62.000 | 53.7-69.7 | 25.300 | 18.300 | 2.4 to 33.5 | 2.840 |
|   wind 15+ (first 3 h) | 92 | 55-37-0 | 59.800 | 49.6-69.2 | 13.000 | 14.100 | -6.6 to 32.8 | 2.020 |
| all outdoor with forecast (first 3 h) | 1266 | 666-584-16 | 53.300 | 50.5-56.0 | 21.400 | 1.700 | -3.6 to 6.9 | 0.210 |
| flagged (whole game) | 235 | 141-92-2 | 60.500 | 54.1-66.6 | 36.200 | 15.400 | 3.6 to 26.8 | 2.340 |
|   rain/snow (whole game) | 164 | 100-62-2 | 61.700 | 54.1-68.9 | 28.900 | 17.600 | 3.1 to 31.6 | 2.690 |
|   wind 15+ (whole game) | 91 | 55-36-0 | 60.400 | 50.2-69.9 | 14.000 | 15.400 | -3.5 to 34.3 | 2.480 |
|   only flagged by whole game | 26 | 14-11-1 | 56.000 | 37.1-73.3 | 1.700 | 6.600 | -30.1 to 43.4 | 1.440 |
| all outdoor with forecast (whole game) | 1266 | 666-584-16 | 53.300 | 50.5-56.0 | 21.400 | 1.700 | -3.6 to 6.8 | 0.210 |
| whole-game flagged, 2018 | 31 | 17-14-0 | 54.800 | 37.8-70.8 | 1.500 | 4.700 | -26.3 to 35.5 | 2.320 |
| whole-game flagged, 2019 | 44 | 24-20-0 | 54.500 | 40.1-68.3 | 1.800 | 4.100 | -21.9 to 34.5 | 1.170 |
| whole-game flagged, 2020 | 24 | 16-8-0 | 66.700 | 46.7-82.0 | 6.500 | 27.300 | -12.5 to 59.1 | 5.620 |
| whole-game flagged, 2021 | 35 | 23-12-0 | 65.700 | 49.2-79.2 | 8.900 | 25.400 | -7.3 to 52.7 | 2.870 |
| whole-game flagged, 2022 | 28 | 18-10-0 | 64.300 | 45.8-79.3 | 6.400 | 22.700 | -11.4 to 56.8 | 0.960 |
| whole-game flagged, 2023 | 43 | 31-11-1 | 73.800 | 58.9-84.7 | 17.200 | 40.000 | 15.4 to 64.3 | 3.810 |
| whole-game flagged, 2024 | 30 | 12-17-1 | 41.400 | 25.5-59.3 | -6.100 | -20.300 | -52.1 to 14.5 | 0.020 |

Notes
- The rule's thresholds were fixed before this test (2026-11-29 guard proposal), but the idea of betting the under
  came from looking at 2019-2024 results today, so this is not a clean out-of-sample test. A forward record is the
  real test.
- Result is consistent with the line under-reacting to forecast rain found in weather_forecast_backtest.md.
- 2024 lost (41%); one season is noise at n=30, but it could also be the market catching up.
- -110 is assumed; real prices on weather unders are often worse once the line moves.
