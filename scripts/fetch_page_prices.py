"""Current prices at sportsbooks and exchanges for the picks page's "best price" line (docs/picks_refresh.md, step 6c).

    python scripts/fetch_page_prices.py --db /tmp/picks.duckdb --out /tmp/best_prices.json

Two sources, each optional: if one fails, the file is written with the other and says so, and the page still builds.

* Books, Novig and ProphetX: starts the "Capture odds" workflow with mode=page (2 ParlayAPI credits, budget rules in
  ``collectors.capture``), waits for it, and opens the file it leaves on the `page-prices` branch. The key is in the
  project's private folder. ``--no-dispatch`` reads the latest file without starting a run.
* Kalshi: its public market-data API, no key needed, with every line and the size available at each price. It limits
  requests from shared addresses, so the first source carries its main lines as a backup.

Vendor terms allow private use only: the output stays in /tmp and the private page. Never commit it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.collectors.capture import import_export_file  # noqa: E402
from nfl_market.data.games import load_games  # noqa: E402
from nfl_market.markets.best_price import decimal, kalshi_quotes  # noqa: E402

REPO = "wbblanck/market-hawk"
WORKFLOW = "capture-odds.yml"
BRANCH = "page-prices"
KEY = "/mnt/project-files/market-hawk/keys/page_prices_key.pem"
CERT = ROOT / "config" / "page_prices_cert.pem"
KALSHI = "https://external-api.kalshi.com/trade-api/v2/events?series_ticker={}&status=open&with_nested_markets=true&limit=200"
FEED_MAX_AGE = pd.Timedelta(hours=2)


def sh(*cmd: str) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed: {r.stderr.strip()[:300]}")
    return r.stdout


def slate_games(db: str) -> list[dict]:
    with duckdb.connect(db, read_only=True) as con:
        ids = {r[0] for r in con.execute("select distinct event_id from quote_snapshots").fetchall()}
    g = load_games()
    g = g[g["game_id"].isin(ids)]
    return [dict(id=r.game_id, away=r.away_team, home=r.home_team, kick=pd.Timestamp(r.kickoff_utc)) for r in g.itertuples()]


def run_workflow(ref: str, timeout_s: int) -> None:
    """Start mode=page and wait for it to finish."""
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=15)
    sh("gh", "api", "-X", "POST", f"repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches", "-f", f"ref={ref}", "-f", "inputs[mode]=page")
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        time.sleep(15)
        runs = json.loads(sh("gh", "api", f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs?event=workflow_dispatch&per_page=10"))["workflow_runs"]
        mine = [r for r in runs if pd.Timestamp(r["created_at"]) >= start and r["head_branch"] == ref]
        if mine and mine[-1]["status"] == "completed":
            if mine[-1]["conclusion"] != "success":
                raise RuntimeError(f"capture run {mine[-1]['id']} ended as {mine[-1]['conclusion']}")
            return
    raise RuntimeError(f"capture run did not finish within {timeout_s} s")


def feed_quotes(ids: set[str], key: str) -> list[dict]:
    """Quotes from the encrypted file on the page-prices branch; raises if it is older than two hours."""
    sh("git", "fetch", "-q", "--depth", "1", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    with tempfile.TemporaryDirectory() as tmp:
        blob, plain, db = (str(Path(tmp) / n) for n in ("prices.cms", "prices.jsonl.gz", "prices.duckdb"))
        with open(blob, "wb") as f:
            subprocess.run(["git", "show", f"origin/{BRANCH}:prices.cms"], stdout=f, check=True, cwd=ROOT)
        sh("openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-in", blob, "-inkey", key, "-recip", str(CERT), "-out", plain)
        import_export_file(plain, db)
        with duckdb.connect(db, read_only=True) as con:
            q = con.execute("select * from quote_snapshots where market in ('spread', 'total')").df()
    at = pd.to_datetime(q["captured_at_utc"], utc=True)
    if q.empty or pd.Timestamp.now(tz="UTC") - at.max() > FEED_MAX_AGE:
        raise RuntimeError("the price file is empty or more than two hours old")
    q = q[q["event_id"].isin(ids)]
    return [{"game_id": r.event_id, "market": r.market, "sel": r.selection, "line": float(r.line),
             "price": decimal(int(r.odds_american)), "venue": r.book, "size": None} for r in q.itertuples()]


def fetch_kalshi(games: list[dict]) -> list[dict]:
    events: list[dict] = []
    for series in ("KXNFLSPREAD", "KXNFLTOTAL"):
        for wait in (5, 10, 20, 40, None):
            try:
                with urllib.request.urlopen(KALSHI.format(series), timeout=30) as r:
                    events += json.load(r)["events"]
                break
            except Exception:  # noqa: BLE001  mostly "too many requests"
                if wait is None:
                    raise
                time.sleep(wait)
        time.sleep(3)
    return kalshi_quotes(events, games)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the slate's DuckDB file (its games are the ones looked up)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=KEY)
    ap.add_argument("--ref", default="main", help="branch to run the workflow from")
    ap.add_argument("--no-dispatch", action="store_true", help="read the last price file without starting a run")
    ap.add_argument("--timeout", type=int, default=480, help="seconds to wait for the workflow")
    a = ap.parse_args(argv)
    games = slate_games(a.db)
    quotes: list[dict] = []
    missing: list[str] = []

    def feed():
        if not a.no_dispatch:
            run_workflow(a.ref, a.timeout)
        return feed_quotes({g["id"] for g in games}, a.key)

    # the feed carries Kalshi's main lines too; they are used only when Kalshi's own prices did not come through
    for name, get in (("sportsbooks, Novig and ProphetX", feed), ("Kalshi", lambda: fetch_kalshi(games))):
        try:
            got = get()
            if not got:
                raise RuntimeError("no prices for these games")
            quotes += got
        except Exception as exc:  # noqa: BLE001  a missing source must never block the page
            missing.append(name)
            print(f"{name}: no prices ({exc})")
    if "Kalshi" not in missing:
        quotes = [q for q in quotes if q["venue"] != "kalshi" or q["size"] is not None]
    elif any(q["venue"] == "kalshi" for q in quotes):
        missing.remove("Kalshi")
        print("Kalshi: using the feed's main lines instead (no sizes)")
    checked = pd.Timestamp.now(tz="UTC").isoformat()
    Path(a.out).write_text(json.dumps({"checked_at": checked, "missing": missing, "quotes": quotes}))
    n = pd.Series([q["venue"] for q in quotes], dtype=object).value_counts().to_dict()
    print(f"wrote {a.out}: {len(quotes)} prices for {len({q['game_id'] for q in quotes})} of {len(games)} games, by venue {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
