# TabPFN beyond-the-line follow-up

Pre-registered follow-up (section B of preregistration_hf_review.md): the section A slope and hit-rate tests on the TabPFN out-of-fold predictions, against the all-history ridge_v3 reference. Line = nflverse spread_line / total_line. One-sided 95% bounds, season-week cluster bootstrap, 10,000 draws. 2025 not read.

| target | n | slope_tabpfn | slope_tabpfn_lo95 | p1_tabpfn | picks_tabpfn | hit_tabpfn | p2_tabpfn | slope_tabpfn_2015_2019 | slope_tabpfn_2020_2024 | slope_ridge | slope_ridge_lo95 | p1_ridge | picks_ridge | hit_ridge | p2_ridge | slope_ridge_2015_2019 | slope_ridge_2020_2024 | diff_slope_lo95 | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| margin | 2743 | 0.0691 | -0.0681 | 0.2116 | 1547 | 0.5036 | 0.9473 | 0.1044 | 0.0451 | 0.1157 | -0.0104 | 0.0654 | 1581 | 0.5123 | 0.8259 | 0.1302 | 0.0921 | -0.1148 | False |
| total | 2743 | 0.1188 | -0.0105 | 0.0658 | 1668 | 0.5162 | 0.7413 | 0.0519 | 0.1480 | 0.0132 | -0.1107 | 0.4271 | 1618 | 0.5025 | 0.9592 | -0.0131 | 0.0068 | 0.0174 | False |
