# Segment search: where does the model (or a simple side rule) beat the line? (research)

Generated 2026-11-29 21:47 UTC by `python scripts/experiments/segment_search.py` (4s). Research only; production unchanged. Pre-registered design in the script docstring.

Games: 2743 graded games 2015-2024 (regular season and playoffs) with out-of-fold ridge_v3 predictions (walk-forward, T = kickoff - 24h). Line = nflverse spread/total (close-like). Discovery 2015-2020, confirmation 2021-2024. 2025 (holdout) and 2026 were not read. -110 assumed (break-even 52.38%).

## Headline

**No segment survived.** Nothing passed both the multiple-comparison correction on 2015-2020 and the out-of-sample check on 2021-2024.
 Of the 20 segments carried to confirmation, 6 beat 52.38% on 2021-2024 (about 10 would by coin flip if there were no signal, since each is ~50/50).

## Overall, no segment

| rule | seasons | W-L | hit % |
|---|---|---|---|
| follow model (spread) | 2015-2020 | 807-755 | 51.7 |
| follow model (spread) | 2021-2024 | 554-553 | 50.0 |
| follow model (spread) | 2015-2024 | 1361-1308 | 51.0 |
| favorite | 2015-2020 | 745-813 | 47.8 |
| favorite | 2021-2024 | 544-563 | 49.1 |
| favorite | 2015-2024 | 1289-1376 | 48.4 |
| home team | 2015-2020 | 740-793 | 48.3 |
| home team | 2021-2024 | 535-548 | 49.4 |
| home team | 2015-2024 | 1275-1341 | 48.7 |
| follow model (total) | 2015-2020 | 799-790 | 50.3 |
| follow model (total) | 2021-2024 | 577-549 | 51.2 |
| follow model (total) | 2015-2024 | 1376-1339 | 50.7 |
| under | 2015-2020 | 808-781 | 50.8 |
| under | 2021-2024 | 590-536 | 52.4 |
| under | 2015-2024 | 1398-1317 | 51.5 |

## How many 'hits' would chance produce? (discovery 2015-2020)

Null = 500 runs that flip every game's cover/over result at random, keeping the overlap between segments.

| family | tests | p<0.05 | expected p<0.05 if no signal (5%) | p<0.01 | null p<0.01 median [95th pct] | share of null runs with >= as many p<0.01 | best p | share of null runs with a smaller best p | BH q=0.10 survivors |
|---|---|---|---|---|---|---|---|---|---|
| primary (1- and 2-way) | 2702 | 128 | 135 | 10 | 18 [59] | 0.768 | 0.002 | 0.836 | 0 |
| secondary (3-way) | 11564 | 484 | 578 | 53 | 74 [205] | 0.720 | 0.001 | 0.856 | 0 |

## Segments carried to confirmation (BH survivors + 20 best discovery p-values, primary family)

Direction is fixed by discovery; confirmation scores the same bet. `survives` = confirmation hit > 52.38% and one-sided p < 0.05/20.

| segment | bet | disc W/N | disc hit % | disc_p | bh_pass | confirm N | confirm hit % | conf_p_one_sided | confirm units | 2015-24 hit % | survives |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spread 10+ & fav won last game | under | 75/116 | 64.655 | 0.002 | False | 87 | 42.529 | 0.934 | -16.367 | 55.172 | False |
| total 45-48.5 & fav lost last game | away team | 111/180 | 61.667 | 0.002 | False | 114 | 57.018 | 0.080 | 10.085 | 59.864 | False |
| not cold fc & fav lost last game | underdog | 98/158 | 62.025 | 0.003 | False | 216 | 53.704 | 0.154 | 5.444 | 57.219 | False |
| fair weather fc & fav lost last game | underdog | 99/162 | 61.111 | 0.006 | False | 217 | 54.839 | 0.087 | 10.171 | 57.520 | False |
| spread 10+ & daytime | under | 98/161 | 60.870 | 0.007 | False | 110 | 48.182 | 0.683 | -8.823 | 55.720 | False |
| spread 10+ & no QB out | under | 109/181 | 60.221 | 0.007 | False | 128 | 46.094 | 0.835 | -15.369 | 54.369 | False |
| spread 10+ | under | 115/192 | 59.896 | 0.007 | False | 139 | 47.482 | 0.751 | -13.006 | 54.683 | False |
| spread 10+ & no short week | under | 110/183 | 60.109 | 0.008 | False | 129 | 46.512 | 0.811 | -14.460 | 54.487 | False |
| off a bye & outdoor | follow model (spread) | 89/145 | 61.379 | 0.008 | False | 87 | 55.172 | 0.196 | 4.632 | 59.052 | False |
| away rests 2+ more & daytime | underdog | 102/169 | 60.355 | 0.009 | False | 101 | 46.535 | 0.787 | -11.277 | 55.185 | False |
| non-divisional & fav lost last game | underdog | 200/351 | 56.980 | 0.010 | False | 267 | 49.064 | 0.643 | -16.921 | 53.560 | False |
| same zone & fav lost last game | underdog | 137/234 | 58.547 | 0.011 | False | 153 | 52.941 | 0.259 | 1.629 | 56.331 | False |
| wk 5-9 & fav lost last game | underdog | 101/168 | 60.119 | 0.011 | False | 125 | 46.400 | 0.814 | -14.278 | 54.266 | False |
| no short week & model on dog | follow model (spread) | 486/895 | 54.302 | 0.011 | False | 715 | 51.329 | 0.250 | -14.397 | 52.981 | False |
| away rests 2+ more & model on dog | follow model (spread) | 81/132 | 61.364 | 0.011 | False | 81 | 41.975 | 0.940 | -16.094 | 53.991 | False |
| non-divisional & 1 zone | follow model (spread) | 175/305 | 57.377 | 0.012 | False | 221 | 45.701 | 0.911 | -28.191 | 52.471 | False |
| spread 10+ & not west-early | under | 109/183 | 59.563 | 0.012 | False | 137 | 46.715 | 0.804 | -14.824 | 54.062 | False |
| divisional & fair weather fc | away team | 99/165 | 60.000 | 0.012 | False | 207 | 53.140 | 0.202 | 2.990 | 56.183 | False |
| spread 10+ & no bye | under | 99/165 | 60.000 | 0.012 | False | 121 | 45.455 | 0.862 | -16.005 | 53.846 | False |
| non-divisional & away rests 2+ more | underdog | 83/136 | 61.029 | 0.013 | False | 90 | 38.889 | 0.987 | -23.185 | 52.212 | False |

## Pre-registered lead from earlier work: under when the bad-weather guard flags (forecast)

Found on 2019-2024 data earlier today, so 2021-2024 is NOT a clean confirmation for it. Shown for reference only.

| period | under W-L | hit % | p (one-sided vs 50%) |
|---|---|---|---|
| 2018-2020 (discovery seasons) | 58-40 | 59.184 | 0.043 |
| 2021-2024 (confirmation seasons) | 88-52 | 62.857 | 0.001 |
| 2018-2024 | 146-92 | 61.345 | 0.000 |

## Single segments that went the same way in both halves (post-hoc watch list, NOT evidence)

Picked after looking at both periods, so this is exactly the data-mining the design guards against. Of 208 single segments with 150+ bets, 20 went the same way above 52.38% in both halves; with no signal at all about 15 would (exact binomial expectation). Useful only as candidates to track forward on our own 2026+ closing lines.

| segment | bet | N 2015-24 | 2015-20 hit % | 2021-24 hit % | 2015-24 hit % | p 2015-24 (one-sided, uncorrected) |
|---|---|---|---|---|---|---|
| MNF | under | 186 | 57.143 | 58.025 | 57.527 | 0.024 |
| off a bye | follow model (spread) | 324 | 58.706 | 55.285 | 57.407 | 0.004 |
| SNF | follow model (total) | 179 | 56.604 | 56.164 | 56.425 | 0.050 |
| SNF | under | 179 | 53.774 | 60.274 | 56.425 | 0.050 |
| total 49+ | away team | 533 | 54.039 | 60.920 | 56.285 | 0.002 |
| primetime | under | 561 | 53.894 | 57.917 | 55.615 | 0.004 |
| away rests 2+ more | under | 322 | 53.500 | 59.016 | 55.590 | 0.025 |
| wk 1-4 | underdog | 620 | 54.155 | 56.680 | 55.161 | 0.006 |
| MNF | underdog | 183 | 55.340 | 53.750 | 54.645 | 0.118 |
| MNF | away team | 178 | 56.000 | 52.564 | 54.494 | 0.130 |
| home rests 2+ more | follow model (spread) | 298 | 53.216 | 55.118 | 54.027 | 0.091 |
| total <=40.5 | home team | 354 | 54.878 | 53.158 | 53.955 | 0.076 |
| fav lost last game | away team | 974 | 53.710 | 53.922 | 53.799 | 0.010 |
| away rests 2+ more | away team | 322 | 54.500 | 52.459 | 53.727 | 0.100 |
| wk 5-9 | follow model (spread) | 691 | 53.922 | 53.357 | 53.690 | 0.029 |
| wk 1-4 | away team | 613 | 53.243 | 54.321 | 53.670 | 0.038 |
| total 41-44.5 | under | 906 | 53.021 | 53.944 | 53.422 | 0.021 |
| fair weather fc | follow model (total) | 1046 | 53.913 | 52.730 | 53.250 | 0.019 |
| cold fc <40F | under | 252 | 52.778 | 53.472 | 53.175 | 0.172 |
| total <=40.5 | follow model (total) | 372 | 52.941 | 52.475 | 52.688 | 0.162 |

## Small segments below the 100-bet minimum (QB out), 2015-2024, not tested

| segment | bet | W-L | hit % |
|---|---|---|---|
| home QB out | follow model (spread) | 28-21 | 57.143 |
| home QB out | favorite | 23-26 | 46.939 |
| home QB out | home team | 25-23 | 52.083 |
| home QB out | follow model (total) | 24-26 | 48.000 |
| home QB out | under | 26-24 | 52.000 |
| away QB out | follow model (spread) | 26-25 | 50.980 |
| away QB out | favorite | 27-24 | 52.941 |
| away QB out | home team | 23-28 | 45.098 |
| away QB out | follow model (total) | 25-25 | 50.000 |
| away QB out | under | 28-22 | 56.000 |
| any QB out | follow model (spread) | 53-46 | 53.535 |
| any QB out | favorite | 50-49 | 50.505 |
| any QB out | home team | 47-51 | 47.959 |
| any QB out | follow model (total) | 48-51 | 48.485 |
| any QB out | under | 54-45 | 54.545 |

## Secondary family (3-way), 10 best discovery p-values (exploratory, not confirmed)

| strategy | segment | bet | disc_n | disc_hit | disc_p | bh_pass | conf_n | conf_hit |
|---|---|---|---|---|---|---|---|---|
| ats_fav | wk 5-9 & daytime & fav lost last game | underdog | 133 | 0.353 | 0.001 | False | 93 | 0.527 |
| ats_fav | not cold fc & not west-early & fav lost last game | underdog | 146 | 0.363 | 0.001 | False | 207 | 0.454 |
| ou_under | spread 10+ & no short week & fav won last game | under | 108 | 0.657 | 0.001 | False | 79 | 0.405 |
| ou_model | rest equal & primetime & model on under | follow model (total) | 135 | 0.637 | 0.002 | False | 74 | 0.568 |
| ats_home | total 45-48.5 & not west-early & fav lost last game | away team | 166 | 0.380 | 0.002 | False | 109 | 0.422 |
| ats_fav | no short week & not cold fc & fav lost last game | underdog | 143 | 0.371 | 0.002 | False | 199 | 0.462 |
| ats_fav | wk 5-9 & no short week & fav lost last game | underdog | 152 | 0.375 | 0.003 | False | 110 | 0.527 |
| ats_home | total 45-48.5 & no short week & fav lost last game | away team | 170 | 0.382 | 0.003 | False | 106 | 0.415 |
| ats_model | away rests 2+ more & daytime & model on dog | follow model (spread) | 115 | 0.643 | 0.003 | False | 65 | 0.431 |
| ats_fav | outdoor & not cold fc & fav lost last game | underdog | 158 | 0.380 | 0.003 | False | 216 | 0.463 |

Hit rates in this table are for the strategy as named (not the discovery direction).

Full test table: `data/processed/segment_search_tests.csv` (gitignored, regenerate with the script).
