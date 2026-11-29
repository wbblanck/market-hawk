"""List the Open-Meteo forecast URL for each outdoor stadium with a game in the next N days.

For cloud sessions, where api.open-meteo.com is blocked: fetch each URL another way (e.g. a Firecrawl scrape,
rawHtml) and save the JSON body as ``<dir>/<stadium_id>.json``, then run
``price_slate.py --record-bets --weather-dir <dir>``.

    python scripts/weather_urls.py [--days 7] [--as-of 2026-11-29T12:00Z]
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
from nfl_market.data.weather import forecast_url


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=8.0)
    ap.add_argument("--as-of", default=None)
    args = ap.parse_args(argv)
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    g = load_games()
    g = g[(g.kickoff_utc > as_of) & (g.kickoff_utc <= as_of + pd.Timedelta(days=args.days)) & g.home_score.isna()]
    g = g[g.roof.astype("string").str.lower().eq("outdoors").fillna(False)]
    sid = _read_raw(None).set_index("game_id")["stadium_id"]
    for s in sorted(set(sid.reindex(g.game_id).dropna())):
        print(f"{s}\t{forecast_url(s) if s in STADIUMS else 'NO COORDINATES'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
