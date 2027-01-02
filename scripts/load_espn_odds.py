"""Load an ESPN scoreboard JSON (DraftKings close prices) into a MarketStore as paper-pricing quotes.

    python scripts/load_espn_odds.py ESPN_JSON DB_PATH

The cloud sandbox blocks site.api.espn.com, so the JSON is fetched with Firecrawl
(`https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?limit=100`, no dates parameter: date
ranges return HTTP 400). Only unplayed games are loaded. ``captured_at_utc`` is the load time, never ESPN's.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.data.store import MarketStore

j = json.load(open(sys.argv[1]))
games = pd.read_csv(ROOT / "data" / "raw" / "nflverse_games.csv")
fix = {"LAR": "LA", "WSH": "WAS"}
now = pd.Timestamp.now(tz="UTC")
SEASON = now.year if now.month >= 3 else now.year - 1
rows = []
def side(o, market, s):
    """(line text, American odds) of one side, or None while DraftKings shows it as OFF or leaves it out."""
    c = ((o.get(market) or {}).get(s) or {}).get("close") or {}
    try:
        return str(c.get("line")).replace("PK", "0"), int(str(c["odds"]).replace("+", "").replace("EVEN", "100"))
    except (KeyError, ValueError):
        return None
for e in j["events"]:
    if e["status"]["type"]["name"] != "STATUS_SCHEDULED":
        continue
    c = e["competitions"][0]
    t = {x["homeAway"]: fix.get(x["team"]["abbreviation"], x["team"]["abbreviation"]) for x in c["competitors"]}
    gm = games[(games.home_team == t["home"]) & (games.away_team == t["away"]) & (games.season == SEASON)]
    if len(gm) != 1:
        print("no game", t); continue
    g = gm.iloc[0]
    ko = pd.Timestamp(e["date"]).tz_convert("UTC")
    o = (c.get("odds") or [None])[0] or {}
    ps = [side(o, "pointSpread", s) for s in ("home", "away")]
    tt = [side(o, "total", s) for s in ("over", "under")]
    if None in ps or None in tt:  # the page and the pricing need both markets, so the game waits for the next refresh
        off = " and ".join(n for n, m in (("spread", ps), ("total", tt)) if None in m)
        print(f"LEFT OUT {g.game_id}: DraftKings {off} is off the board"); continue
    def add(market, sel, line, odds):
        sid = hashlib.sha1(f"{g.game_id}|{market}|{sel}|{line}|{now}".encode()).hexdigest()[:20]
        rows.append(dict(snapshot_id=sid, event_id=g.game_id, season=SEASON, week=int(g.week), kickoff_utc=ko,
                         captured_at_utc=now, book="draftkings", market=market, selection=sel, line=line,
                         odds_american=odds, is_live=False, source="espn_scoreboard"))
    for s, (line, price) in zip(("home", "away"), ps):
        add("spread", s, float(line), price)
    for s, (line, price) in zip(("over", "under"), tt):
        add("total", s, float(line.lstrip("ou")), price)
    ml = {s: side(o, "moneyline", s) for s in ("home", "away")}
    if None in ml.values():
        print(f"{g.game_id}: moneyline is off the board, spread and total kept"); continue
    for s, (_, price) in ml.items():
        add("moneyline", s, float("nan"), price)
df = pd.DataFrame(rows)
print(len(df), df.event_id.nunique(), "games")
store = MarketStore(sys.argv[2])
print(store.append_quotes_report(df))
