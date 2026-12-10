# Weather (Open-Meteo)

Source: [Open-Meteo](https://open-meteo.com) (free, no API key, CC-BY 4.0; non-commercial use). Stadium
coordinates: `src/nfl_market/data/stadiums.py` (open-air stadiums, keyed by nflverse `stadium_id`).

## Which games get a weather check

`stadiums.venue_kind(stadium_id, roof)` sorts every game into outdoor, roofed or unknown:

* **outdoor**: the venue is in `STADIUMS` (this wins over the nflverse roof label), or nflverse says `outdoors`.
* **roofed** (skipped, never blocked, no weather input): nflverse says dome / closed / open (retractable), or the
  roof is blank and the venue is in `ROOFED_STADIUMS`. Retractable roofs stay skipped on purpose: the roof is
  decided on game day.
* **unknown**: roof blank and the venue is on neither list. Reported as `weather_unknown` (picks refresh prints
  `weather <game_id>: roof and stadium unknown ...`), the guard fails open, and the model's weather inputs are NaN
  (median-imputed), not zero. Before 2026-12-10 such a game was silently treated as indoors.

International venues (2026-12-10 check of nflverse `games.csv` 2018-2026): Melbourne (`MEL00`), Munich (`MUN01`),
Paris (`PAR00`) and Rio (`RIO00`) had no entry, and nflverse labels the first three "dome" and Rio "open" although
their pitches are open to the sky, so they are now on the outdoor list. Madrid (`MAD01`, retractable) is on the roofed
list. Dublin (Croke Park) and Berlin (Olympiastadion) were 2025 games that nflverse stores under the home team's
stadium (PIT00, IND00); as 2025 is a locked holdout those rows are untouched, but `DUB00` / `BER00` coordinates are
in place and `resolve_venue` maps a game by stadium name when nflverse puts the wrong id on it (2026 week 5 PHI at
JAX, played at Tottenham, is `JAX00` in nflverse). NFLWeather has pages for these games under the nflverse home
team's URL and shows the real venue (checked: Munich and Madrid, 2026).

## Live: ridge_v3 (default model since 2026-11-29)

`ridge_v3` = ridge_v2 plus five weather columns (`nfl_market.features.weather`: outdoor, wind, wind above
10 mph, degrees below 40 F, rain/snow). Training rows use recorded weather (nflverse `games.csv` temp/wind and
the play-by-play weather text, kept in `data/raw/nflverse_ext/game_weather.parquet`). Games being priced use
the stadium forecast that `price_slate.py` fetches (or reads from `--weather-dir`). An outdoor game with no
forecast gets NaN weather (median-imputed), so it is priced like an average outdoor game. Walk-forward OOF
rows (`run_walkforward.py`) use recorded weather, which is slightly optimistic for the distribution fit.

## Live: bad-weather guard on total bets

`scripts/price_slate.py --record-bets` looks up the hourly forecast for every outdoor game it prices
(`nfl_market.data.weather`) and records **no total bets** when the forecast for kickoff .. kickoff + 3 h (about the whole game) shows
wind >= 15 mph or >= 1.0 mm of rain/snow. Before ridge_v3 the models ignored weather and their totals ran high in
those games (2015-2024: about +3 points in 15+ mph wind, +5 in rain/snow;
`docs/results/experiments/weather_backtest.md`). The guard stays on with ridge_v3 because weather did not
beat the line in the backtest. Spread and moneyline bets are unaffected.

* Forecasts are saved to `weather_forecasts.csv` next to the DuckDB file.
* No forecast (network blocked, unknown stadium): the game is not blocked and is printed as
  `forecast unavailable`, so the gap is visible.
* Cloud sessions cannot reach `api.open-meteo.com`. Run `python scripts/weather_urls.py --days 7`, fetch each
  URL another way (Firecrawl scrape, `rawHtml`), save the body as `<dir>/<stadium_id>.json`, and pass
  `--weather-dir <dir>`. GitHub Actions and Will's computer can fetch directly.
* `--weather off` disables the guard.

### Second source: NFLWeather (guard only)

[NFLWeather](https://www.nflweather.com) (USA Today Sports Media Group) publishes National Weather Service
forecasts per game and quarter: temperature, wind, gusts and chance of precipitation. Will picked it as the
trusted live source on 2026-11-29, after Open-Meteo forecast 0.8 mm of rain for LV at CLE (week 12) while the
NWS had 98% "definite rain" all game.

`nfl_market.data.nflweather` reads saved game pages and `price_slate.py --nflweather-dir <dir>` blocks total bets
when **either** source says bad weather. By NFLWeather, that is a four-quarter average chance of precipitation of
50% or more, or average wind of 15 mph or more. The 50% line is a judgement call, not a fitted value: NFLWeather
has no forecast archive, so it cannot be backtested, and it is not used as a model input (`ridge_v3` keeps the
Open-Meteo amounts it was tested with).

* `python scripts/weather_urls.py --days 7 --nflweather` lists `<game_id><TAB><url>` per outdoor game; scrape each
  page (Firecrawl, markdown) to `<dir>/<game_id>.md`.
* A missing or unreadable page leaves the Open-Meteo decision as it is (fails open).
* robots.txt allows all paths (checked 2026-11-29). Use is a dozen page reads twice a week for a private page.

## Backtest: archived day-ahead forecasts

`scripts/experiments/weather_backtest.py --forecast` uses the Open-Meteo
[Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) (`*_previous_day1`, model `jma_gsm`,
the only model with wind and precipitation archived back to 2018). One request per stadium for
2018-09-01..2025-02-15, cached gzipped at `data/raw/forecasts/<stadium_id>.json.gz` (gitignored). The 2025
holdout season is not covered by the request range.

Recorded game weather (nflverse `games.csv` `temp`/`wind`, play-by-play `weather` text) is used only for the
optimistic reference run; nflverse stopped filling it for 2026 after week 4.
