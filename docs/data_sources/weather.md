# Weather (Open-Meteo)

Source: [Open-Meteo](https://open-meteo.com) (free, no API key, CC-BY 4.0; non-commercial use). Stadium
coordinates: `src/nfl_market/data/stadiums.py` (outdoor stadiums only, keyed by nflverse `stadium_id`).

## Live: ridge_v3 (default model since 2026-11-29)

`ridge_v3` = ridge_v2 plus five weather columns (`nfl_market.features.weather`: outdoor, wind, wind above
10 mph, degrees below 40 F, rain/snow). Training rows use recorded weather (nflverse `games.csv` temp/wind and
the play-by-play weather text, kept in `data/raw/nflverse_ext/game_weather.parquet`). Games being priced use
the stadium forecast that `price_slate.py` fetches (or reads from `--weather-dir`). An outdoor game with no
forecast gets NaN weather (median-imputed), so it is priced like an average outdoor game. Walk-forward OOF
rows (`run_walkforward.py`) use recorded weather, which is slightly optimistic for the distribution fit.

## Live: bad-weather guard on total bets

`scripts/price_slate.py --record-bets` looks up the hourly forecast for every outdoor game it prices
(`nfl_market.data.weather`) and records **no total bets** when the forecast for kickoff .. kickoff + 2 h shows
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

## Backtest: archived day-ahead forecasts

`scripts/experiments/weather_backtest.py --forecast` uses the Open-Meteo
[Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) (`*_previous_day1`, model `jma_gsm`,
the only model with wind and precipitation archived back to 2018). One request per stadium for
2018-09-01..2025-02-15, cached gzipped at `data/raw/forecasts/<stadium_id>.json.gz` (gitignored). The 2025
holdout season is not covered by the request range.

Recorded game weather (nflverse `games.csv` `temp`/`wind`, play-by-play `weather` text) is used only for the
optimistic reference run; nflverse stopped filling it for 2026 after week 4.
