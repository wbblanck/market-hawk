# Football data analyst, round 2

## 1. Mathematician's Proposal 1: match, no look-ahead found
| Spreads, 2015-24 | Theirs | Mine |
|---|---|---|
| Fade alone | 1350-1201 | 1350-1201 |
| Side ridge | 1326-1225 | 1326-1225 |
| Vote | 1360-1191 | 1360-1191 (53.3%) |

- All three season blocks match too.
- **Wording gap:** "the line being bet" must mean both the spread and the total. Spread alone gives 1373-1178.
- **Streak rating:** I rebuilt it using only results available before each pick. Fourteen picks changed; the vote went 1361-1190.
- **Line:** the game's own line enters only the ridge and the bet comparison. Live, use the line actually available.
- **Concerns:** the fade alone was 263-263 in 2023-24. With a line half a point worse, the vote drops to 50.7%.

Scripts: `r2_check.py`, `r2_roof.py`.

## 2. Statistician's weather-led totals score
I reproduced their 863-719.

| | 2019-21 (their fit) | 2022-24 (check) |
|---|---|---|
| Their score | 430-345 | 433-374 (53.7%) |
| My wind rule | 410-365 | 430-377 (53.3%) |

- In 2022-24 they are level: where we differ, theirs went 162-159.
- In wind of 10+ mph it is nearly my rule: Under 96% of the time.
- Elsewhere it mostly bets Over: 81% indoors, 88% outdoors under 5 mph. I see no football reason for that, since books know the roof. Indoor Overs were only 436-425 in 2006-18.

## 3. Criticism of my proposals
- **"You picked the wind cutoff after seeing the results."** True. Cutoffs 8 to 13 all helped and recorded wind in 2007-18 agrees, but at 53.5%, not 60%. I lower my odds from 80% to 75%, expecting about 0.5 point.
- **"The market may have caught up."** Possible: 2024 was 17-17.
- **"Roof status could leak."** It doesn't: retractable-roof games always count as zero wind, and all 245 windy games were at outdoor stadiums.
- **Withdrawn:** my line-miss spread model as a standalone pick. The vote contains a close relative.

## 4. Rules I would freeze
**Spreads:** the mathematician's three-way vote exactly as written, day-before, ridge inputs including both lines, streak rating using only results available at pick time. Switching to the 1373-1178 version would be choosing by result. Odds it beats Double Dip: 70%. Likely true rate: 51-52%.

**Totals:** if the day-ahead forecast wind is 10 mph or more at an outdoor stadium, pick Under. Otherwise take day-before Double Dip without weather. Retractable roofs count as indoors. Odds: 75%. Likely true rate: 51-52%.

Neither is likely to clear 52.4%. 2026 weeks 1-16 hold about 230 games, too few to prove either rule.

**Tries this round:** about 15 vote variants and 3 totals combinations.
