"""Which exchanges have usable NFL price history on OddsPapi? Coverage and spread only: no result, model or price is read or printed.

Runs in GitHub Actions (open-lines.yml, task `exchange-probe`), before preregistration_exchanges.md was written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import backfill_oddspapi as bf
from nfl_market.data.games import load_games
from nfl_market.holdout import holdout_ids
from nfl_market.integrations.sharp import oddspapi as op
from nfl_market.markets.ticks import board_at, orient

SLUGS = ("kalshi", "polymarket", "polymarket-us", "polymarketus", "novig", "prophetx", "prophet-exchange", "prophetexchange", "sporttrade", "betfair-ex", "sx-bet", "sxbet", "4casters")


def shape(o, depth=0):
    """Field names only, never values."""
    if isinstance(o, dict):
        return {k: shape(v, depth + 1) for k, v in list(o.items())[:12]} if depth < 4 else "{..}"
    if isinstance(o, list):
        return [shape(o[0], depth + 1)] if o else []
    return type(o).__name__


def main() -> int:
    op.MIN_INTERVAL["historical-odds"] = 3.5
    guard = op.QuotaGuard(max_paid=5, floor=150)
    c = op.OddsPapiClient(guard=guard)
    c.account()
    sched, hold = load_games(include_holdout=True), holdout_ids()
    fx = bf.fetch_fixtures(c, op.nfl_tournament_id(c.tournaments()), pd.Timestamp.now(tz="UTC"))
    defs = op.game_line_markets(c.markets())
    m = sorted((x for x in (bf.map_fixture(f, sched, hold)[0] for f in fx) if x), key=lambda g: g["kickoff_utc"])
    pick = [m[i] for i in (3, len(m) // 3, 2 * len(m) // 3, len(m) - 20)]
    for s in SLUGS:
        for j, g in enumerate(pick):
            try:
                b = c.historical(g["fixture_id"], bookmakers=s)
            except op.OddsPapiError as e:
                print(s, f"refused {e.status} {e.code}", flush=True)
                break
            raw = (b.get("bookmakers") or {}).get(s) or {}
            d = op.parse_history(b, defs, g, bookmaker=s)
            print(s, "week", g["week"], "markets", len(raw.get("markets") or {}), "line records", len(d), flush=True)
            if d.empty:
                continue
            if j == 0:
                mk = next(iter(raw["markets"].values()))
                rec = next(iter(next(iter(mk["outcomes"].values()))["players"].values()))[:1]
                print("   fields", json.dumps(shape(rec)))
            ko = pd.Timestamp(g["kickoff_utc"])
            t = orient(d, handicap_is_p1=True)
            for mk in ("spread", "total"):
                q = t[t.market == mk]
                out = {"first_hours_before": round((ko - q.created_at_utc.min()).total_seconds() / 3600, 1) if len(q) else None}
                for h in (144, 24):
                    x = board_at(t, mk, ko - pd.Timedelta(hours=h))
                    out[f"T-{h}h"] = {"two_sided_lines": len(x), "tightest_overround": round(float(x.overround.min()), 4) if len(x) else None,
                                      "lines_under_6pct": int((x.overround < .06).sum()) if len(x) else 0,
                                      "median_limit": float(x.limit_a.median()) if len(x) and x.limit_a.notna().any() else None}
                print("  ", mk, json.dumps(out), flush=True)
    c.account()
    print("quota used", guard.used, "paid", guard.paid_calls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
