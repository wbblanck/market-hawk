# Does the close under-price game-day absences? (post hoc, out of sample)

Generated 2026-11-29 21:27 UTC by `python scripts/experiments/availability_close_check.py`. Method in the script docstring. 2025 not read.

Share of games with the `inact` definition by season: {2017: 0.0, 2018: 0.0, 2019: 1.0, 2020: 1.0, 2021: 1.0, 2022: 1.0, 2023: 1.0, 2024: 1.0}

| line | absences | test seasons | games | slope | slope_se | t | last b_off | last b_def | bets |adj|>=0.5 | hit |adj|>=0.5 | p |adj|>=0.5 | bets |adj|>=1.0 | hit |adj|>=1.0 | p |adj|>=1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spread_line | inj | 2018-2024 | 1942 | -0.455 | 0.900 | -0.506 | 0.026 | -0.173 | 187 | 0.529 | 0.465 | 69 | 0.536 | 0.630 |
| spread_line | miss | 2018-2024 | 1941 | 0.784 | 0.642 | 1.221 | -0.331 | -0.178 | 250 | 0.496 | 0.950 | 57 | 0.474 | 0.791 |
| spread_line | inact | 2020-2024 | 1408 | 0.885 | 0.514 | 1.721 | -0.400 | -0.464 | 525 | 0.501 | 1.000 | 139 | 0.504 | 1.000 |
| sbro_close | inj | 2018-2021 | 1086 | -0.495 | 0.983 | -0.503 | -0.071 | -0.151 | 158 | 0.500 | 1.000 | 70 | 0.529 | 0.720 |
| sbro_close | miss | 2018-2021 | 1085 | 0.037 | 0.836 | 0.044 | -0.206 | -0.086 | 113 | 0.478 | 0.707 | 33 | 0.364 | 0.163 |
| sbro_close | inact | 2020-2021 | 552 | 0.842 | 0.942 | 0.894 | -0.433 | -0.188 | 180 | 0.489 | 0.823 | 49 | 0.531 | 0.775 |
