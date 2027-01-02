# Picks page refresh and results recipe

This is the one copy of the recipe. The scheduled tasks ("Market Hawk picks refresh" Sunday and Wednesday 8:13 AM ET,
"Market Hawk picks results" nightly, "Market Hawk Tuesday number" Tuesday 12:04 PM ET) only point here, so change the steps in this file, not in the task prompts.

Page: https://claude.ai/artifact/298mncXyhMLqFqaSDysdxM (always republish to this URL, never create a new artifact).
Ledger files live in `/mnt/project-files/market-hawk/picks/` (slates in the folder, shadow ledger in `shadow/`).
Paper picks only: research output, never betting advice, never place wagers. Do not commit or push anything to the
repo from a refresh or results run. Run from a clone of `main`.

## A. Picks refresh (Sunday and Wednesday)

Covers the NFL games in the next 7 days. Stop and say exactly what failed rather than publishing a stale or partial page.

1. `pip install -e ".[dev,models,tabpfn]"` (TabPFN is half of the over/under picks; it brings torch and downloads its weights from huggingface.co on first use). Download nflverse games:
   `python -c "import sys; sys.path.insert(0,'src'); from nfl_market.data.games import download_games; download_games(refresh=True)"`.
   Then `python -m nfl_market.data.nflverse_ext` (EPA, injury and game-weather panels; the models will not run without them).
2. Out-of-fold predictions for the price distributions: `python scripts/oof_cache.py`. It reuses the saved ridge_v3
   (spreads) and xgb_v3 (over/unders; the XGBoost + TabPFN average uses the same error spread) walk-forwards from `/mnt/project-files/market-hawk/cache/` when nothing it depends on has changed (a few seconds),
   otherwise it rebuilds the one that changed (a few minutes each) and saves it. It prints `cache hit` or `cache miss` per
   model; say which in the summary. It leaves `data/processed/step3_oof_predictions.parquet` ready for step 6. The full all-model report
   (`python scripts/run_walkforward.py --bootstrap 50`, about 14 minutes, writes `docs/results/step3_walkforward.md`) is
   not part of a refresh. If `oof_cache.py` is missing or fails twice, fall back to
   `python scripts/run_walkforward.py --models ridge_v3,xgb_v3 --oof-only` and say so.
3. Odds: site.api.espn.com is blocked by the cloud proxy, so fetch
   `https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?limit=100` with the Firecrawl scrape tool
   (formats `["rawHtml"]`, maxAge 0). Do NOT pass a dates range (HTTP 400). The response is large and is saved to a file;
   write its rawHtml field to `/tmp/espn.json`. If the scoreboard shows last week's finished games, add
   `&week=N&seasontype=2` for the next week.
4. `python scripts/load_espn_odds.py /tmp/espn.json /tmp/picks.duckdb`. A game whose DraftKings spread or total is off the
   board is printed as LEFT OUT. If one is, fetch the odds again a few minutes later, delete `/tmp/picks.duckdb` and rerun;
   if it is still off, carry on without that game and name it in the summary.
5. Weather (api.open-meteo.com is blocked too).
   - Open-Meteo: `python scripts/weather_urls.py --days 7` prints `<stadium_id><TAB><url>` per outdoor stadium. Fetch each URL
     with Firecrawl (formats `["rawHtml"]`, maxAge 0) with `&forecast_days=16&past_days=92` appended. The longer window
     matters: a plain response is small and comes back inline, where it cannot be written to a file, while the longer one
     (about 94 KB) is saved to a file. Take each saved response's rawHtml (a JSON body), trim every array under `hourly` to
     start at the first hour of today (UTC, the entry `<today>T00:00` in `hourly.time`), and write it to
     `/tmp/weather/<stadium_id>.json` (match files to stadiums by the latitude/longitude in the URL). If a stadium fails,
     carry on and name it in the summary.
   - NFLWeather (Will's trusted source for the bad-weather check): `python scripts/weather_urls.py --days 7 --nflweather`
     prints `<game_id><TAB><url>` per outdoor game. Scrape each (formats `["markdown"]`, maxAge 0). The pages come back
     inline, so write only the four blocks the parser reads to `/tmp/nflweather/<game_id>.md`: for each of Kickoff, Q2, Q3,
     Q4 a line `### <name>`, then `<temp> °F`, `air<wind> mph`, `Prec. Prob.: <n> %` and `Gusts: <n> mph` copied from the
     page. Pages for games more than a few days out may not have quarter forecasts yet; that is fine.
6. `python scripts/price_slate.py --days 7 --db /tmp/picks.duckdb --record-bets --weather-dir /tmp/weather --nflweather-dir /tmp/nflweather`
   (no paper bet can be recorded within 15 minutes of kickoff; the page says so). The default takes spreads from ridge_v3 and
   over/unders from the average of xgb_v3 and TabPFN, all with the forecasts (`docs/results/experiments/rejudge_changes.md`). It must print
   `over/unders: average of xgb_v3 and tabpfn_v2`. If it prints `WARNING: TabPFN could not run`, fix the cause, delete `/tmp/picks.duckdb`, and
   repeat steps 4 and 6 once; if it still cannot run, carry on: all over/unders then come from xgb_v3 alone, the page says so, and so must the summary. No total bets are recorded on outdoor games forecast for 15+ mph wind or 1+ mm of rain/snow
   by Open-Meteo, or for 15+ mph wind or a 50%+ average in-game chance of rain by NFLWeather; the output lists those games
   and any "forecast unavailable" ones. Each of those games gets a 1-unit paper under in
   step 7, a regular paper pick that counts in the record (Will, Dec 24, 2026). Call it a "weather under", never "blocked".
6b. Model race shadow ledger (about 10 minutes, half of it training `tft_v1`): TabPFN and torch (which `tft_v1` needs) come
   from step 1. Run `pip install --no-deps --target /tmp/xgb35 xgboost==3.5.0` (a side copy used only by
   `xgb_v3_huber_35`; the main install must stay below 3.5, because 3.5.0 changes what `xgb_v3_huber` predicts), then
   `python scripts/shadow_track.py --days 7 --weather-dir /tmp/weather --nflweather-dir /tmp/nflweather --out-dir /mnt/project-files/market-hawk/picks/shadow --no-refresh`
   (`--no-refresh` only because step 1 already refreshed the panels). It saves every tracked model's raw margin and total
   (31 models); never place bets from it. It must run BEFORE step 7. If TabPFN, `tft_v1` or `xgb_v3_huber_35` fails, fix the cause and rerun, then delete
   the partial `shadow_*.json` from the failed run; only if it still cannot run, keep the partial file and say so.
6c. Best prices (about 3 minutes; run it right before step 7 so the prices are fresh):
   `python scripts/fetch_page_prices.py --db /tmp/picks.duckdb --out /tmp/best_prices.json`. It starts the "Capture odds"
   workflow with mode=page (2 ParlayAPI credits), waits for it, opens the encrypted result, and reads Kalshi directly.
   It is display only: it never changes a pick, a stake or the DraftKings price a pick is graded on. If a source fails the
   script says so and the page builds without it; name it in the summary and carry on. Never commit or post the price
   file: vendor terms allow private use only, so the page must also stay private while it shows these prices.
7. `python scripts/build_picks_page.py --db /tmp/picks.duckdb --prices /tmp/best_prices.json --out /tmp/picks.html --json /mnt/project-files/market-hawk/picks/slate_<YYYY-MM-DD>.json`.
   The page also marks six-point teaser legs (`src/nfl_market/markets/teasers.py`), a paper tracker with its own line in
   Results; say "teaser leg", never "bet".
   The JSON is the ledger that Results and the Model race tab settle from, so it must be written. Never overwrite an
   earlier slate file: if one for today exists, add a suffix (for example `_pm`). The page has a Picks tab (cards, "Why the
   model says this", Results, the status bar with refresh and results times) and a Model race tab. "How the models
   compare" is built here too: the saved weeks 1-13 numbers plus every finished week since, scored from the shadow ledger
   (`scripts/scorecard_live.py`, nflverse line; a week counts once every game in it is final). `tft_v1` and `xgb_v3_huber_35`
   joined on Dec 22, 2026, so their weeks 14-15 come from a backtest file and the page says so.
8. Publish `/tmp/picks.html` with the Artifact tool to the existing URL. Files under /tmp cannot be attached, so copy the
   page to `/home/user/pub/index.html` first, and read the live artifact first to get its current version.

Finish with a 3-4 sentence summary: games covered, how many paper bets (weather unders included), the biggest model-vs-market gaps, which games the
bad-weather rule gave a weather under (and any stadium with no forecast), the running paper record from the
Results section, whether the shadow ledger saved (and the Model race tab's running tabpfn_v2_wk and blend_rx3 records),
whether the out-of-fold cache hit, and the page link.

## B. Results update (nightly, after games)

Grades finished games on the live page without a refit and without odds.

1. `pip install -e ".[dev]"`.
2. Read the live page with the Artifact tool (read `index.html` of the page URL) so it is saved locally; note the path.
3. `python scripts/update_results.py --page <saved file> --out /tmp/picks_results.html`. It reads the slate JSON ledger in
   `/mnt/project-files/market-hawk/picks/` and nflverse final scores, then rewrites the Results section, the Model race
   tab, the "How the models compare" 2026 numbers (adds each week once every game in it is final), the Final tags and
   the "results checked" time in the status bar. If the picks folder does not exist, stop and say so.
4. If it graded the same number of finished games as the page already shows, do not republish: reply "No new results".
   Otherwise publish `/tmp/picks_results.html` to the existing URL (copy it to `/home/user/pub/index.html` first).

Summary: which games newly finished, how the paper bets settled, the running record, and the page link.

## C. Tuesday number (Tuesday, noon ET)

Paper-tracks `xgb_v3_deep` (the deeper-trees XGBoost) on the lines up Tuesday at noon (Will, Jan 2, 2027). It saves over/under and
spread picks, and never touches the picks page, the slates or the paper bets. The save must happen between 12:00 and 6:00 PM ET.

1. `pip install -e ".[dev,models]"`.
2. `python -c "import sys; sys.path.insert(0,'src'); from nfl_market.data.games import download_games; download_games(refresh=True)"`,
   then the Open-Meteo part of step 5 of Section A (not NFLWeather) into `/tmp/weather`. Name any stadium that fails.
3. `python scripts/tuesday_track.py save --weather-dir /tmp/weather`. It refreshes the nflverse files, reads the DraftKings lines from
   ESPN and writes `/mnt/project-files/market-hawk/picks/tuesday/tuesday_<date>.json`. A saved week is never changed or backfilled.
   - `last week's results are not all in yet`: wait and run it again, up to 5:30 PM ET. If they are still missing then, add
     `--allow-missing` and name the games in the summary.
   - If ESPN cannot be reached, fetch the scoreboard as in step 3 of Section A (with `&week=N&seasontype=2`) and pass `--espn <file>`.
   - `no games in the next 7 days`: reply "No NFL games this week" and stop.
4. `python scripts/tuesday_track.py report --no-refresh` prints the running record.

Summary: this week's over/under and spread picks with their lines in a short table, the running record on both markets (and the same
picks on the closing line), and any game without a line or a forecast. The page's Model race tab shows the tracker from the next
refresh or results run on.

## Where things are

- Model, pricing and tracker code: `scripts/price_slate.py`, `scripts/shadow_track.py`, `scripts/build_picks_page.py`,
  `scripts/picks_results.py`, `scripts/shadow_results.py`, `scripts/update_results.py`.
- Tuesday tracker: `scripts/tuesday_track.py` (Section C), ledger in `picks/tuesday/`.
- Out-of-fold cache: `scripts/oof_cache.py` (key = model code, 2015-2024 data rows, library versions; a changed input
  makes a new file, so a stale cache cannot be reused).
- Best-price line: `src/nfl_market/markets/best_price.py` (fees and how offers are compared), `scripts/fetch_page_prices.py`.
  The exchange fees are fixed in the code with the date they were checked; recheck them now and then.
- Methodology and test registrations: `docs/methodology/experiment_log.md`.
