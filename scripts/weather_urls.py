"""List the Open-Meteo forecast URL for each outdoor stadium with a game in the next N days.

For cloud sessions, where api.open-meteo.com is blocked: fetch each URL another way (e.g. a Firecrawl scrape,
rawHtml) and save the JSON body as ``<dir>/<stadium_id>.json``, then run
``price_slate.py --record-bets --weather-dir <dir>``.

    python scripts/weather_urls.py [--days 7] [--as-of 2026-11-29T12:00Z]

With ``--nflweather`` it lists one NFLWeather page per outdoor game instead, "<game_id><TAB><url>": scrape each
(markdown) to ``<dir>/<game_id>.md`` and pass ``--nflweather-dir <dir>`` to price_slate.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from nfl_market.data.games import _read_raw, load_games
from nfl_market.data.stadiums import STADIUMS
from nfl_market.data.nflweather import game_url
from nfl_market.data.weather import forecast_url


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=8.0)
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--nflweather", action="store_true", help="list NFLWeather game pages instead of Open-Meteo URLs")
    args = ap.parse_args(argv)
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    g = load_games()
    g = g[(g.kickoff_utc > as_of) & (g.kickoff_utc <= as_of + pd.Timedelta(days=args.days)) & g.home_score.isna()]
    sid = _read_raw(None).set_index("game_id")["stadium_id"]
    roof = g.roof.astype("string").str.lower()
    # blank roof (some live-season games) counts as outdoor at a stadium in the outdoor list, as in game_forecasts
    g = g[roof.eq("outdoors").fillna(False) | (roof.isna() & sid.reindex(g.game_id).isin(set(STADIUMS)).to_numpy())]
    if args.nflweather:
        for r in g.sort_values("kickoff_utc").itertuples(index=False):
            print(f"{r.game_id}\t{game_url(r.season, r.week, r.away_team, r.home_team)}")
        return 0
    for s in sorted(set(sid.reindex(g.game_id).dropna())):
        print(f"{s}\t{forecast_url(s) if s in STADIUMS else 'NO COORDINATES'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
