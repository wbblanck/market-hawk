# Three experts on making Double Dip better (2026-12-31)

Three separate Claude Opus sessions, given the roles of football data analyst, mathematician and statistician. Each researched alone on 2015-2024 games, then rebuilt one of the others' ideas from scratch and critiqued it. All rebuilds matched. The rules were written down before being graded on 2026.

## What they settled on
**Spreads, three-way vote (all three experts).** Take the side at least two of these pick:
1. Double Dip.
2. Cover-streak fade: back the team that has been doing worse against the spread this season.
3. A model trained on how far past games landed from the line, instead of on scores.

**Over/unders, weather-led score (mathematician and statistician).** 0.13 x (Double Dip minus the line) + 1.56 x (how much weather moves Double Dip's total). Over if positive, Under if negative.

**Over/unders, wind rule (analyst).** Under when the day-before forecast is 10+ mph outdoors, otherwise Double Dip.

## Results
| Day-before picks | Seasons used to build it | 2026 vs Pinnacle close |
|---|---|---|
| Spreads: Double Dip | 1293-1258 (50.7%), 2015-24 | 109-121 (47.4%) |
| Spreads: three-way vote | 1359-1192 (53.3%), 2015-24 | 127-103 (55.2%) |
| Over/unders: Double Dip with weather | 820-762 (51.8%), 2019-24 | 100-119 (45.7%) |
| Over/unders: weather-led score | 863-719 (54.6%), 2019-24 | 119-100 (54.3%) |
| Over/unders: wind rule | 840-742 (53.1%), 2019-24 | 103-116 (47.0%) |

2026 is weeks 1-16 for spreads and weeks 1-15 for over/unders (no saved forecast yet for week 16). Against nflverse's line the 2026 records are 130-101 for the vote and 122-101 for the weather-led score.

## Cautions
- The 2015-2024 records flatter the rules, because they were built on those seasons. The statistician repeated the spread search on shuffled results: with no real signal, the best find still averaged 51.8%.
- 2026 was a good year for Overs: betting every Over went 121-102 against nflverse's line, about the same as the weather-led score's 122-101. The score's Overs went 75-55 and its Unders 47-46.
- In 2026 the vote changed 46 of Double Dip's spread picks and won 28 of them (nflverse line). It took the home team 51% of the time, so it is not just a home or away lean.
- One season is about 230 games, and luck alone moves a record about 6 points either way.
- A line half a point worse cuts the vote's 2015-2024 rate to 50.7%.
- The picks were formed using closing-type lines. Live, they would use the line on the day before.

