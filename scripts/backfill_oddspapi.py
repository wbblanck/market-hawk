"""Backfill Pinnacle line history for settled 2026 NFL games from OddsPapi (pre-registration 20261130-open-lines-01).

Runs in GitHub Actions only (``.github/workflows/open-lines.yml``); the key is env ``ODDSPAPI_API_KEY``. Writes one
gzipped JSON-lines tick file plus a summary JSON (counts and quota only, no odds). The workflow encrypts the tick
file before it is committed anywhere.

Order of calls (budget: at most 20 paid requests in a run, and never below 150 remaining):
  1. /account (free): read used/limit; stop if usage cannot be read.
  2. /tournaments?sportId=14 (1), /fixtures?tournamentId=NFL&from=2026-08-01&statusId=2 (1, one week at a time
     only if the season call fails), /markets (1).
  3. Probe: one /historical-odds call (free), then /account again. If the used count moved, stop.
  4. The rest of the fixtures' history (free, 5.5 s apart). Fixtures mapping to a 2025 holdout game, or to any
     game outside the 2026 season, are refused before their history is requested.

    python scripts/backfill_oddspapi.py --out out/oddspapi --dry-run   # needs the key; makes only free calls
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import load_games
from nfl_market.holdout import holdout_ids
from nfl_market.integrations.event_mapping import match_game, team_code
from nfl_market.integrations.sharp.oddspapi import (
    PINNACLE,
    OddsPapiClient,
    OddsPapiError,
    numeric_fields,
    QuotaExceeded,
    QuotaGuard,
    game_line_markets,
    nfl_tournament_id,
    parse_history,
)

SEASON = 2026
SEASON_START = "2026-08-01T00:00:00Z"


def _team(f: dict, n: int) -> str | None:
    for k in (f"participant{n}Name", f"participant{n}ShortName", f"participant{n}Abbr"):
        code = team_code(f.get(k))
        if code:
            return code
    return None


def map_fixture(f: dict, games: pd.DataFrame, holdout: frozenset[str]) -> tuple[dict | None, str]:
    """Fixture -> game dict (game_id, season, week, kickoff, home/away, p1_is_home) or (None, reason)."""
    t1, t2 = _team(f, 1), _team(f, 2)
    if not t1 or not t2:
        return None, "unknown_team"
    start = pd.Timestamp(f.get("startTime"))
    if start < pd.Timestamp(SEASON_START):
        return None, "before_2026_season"
    for home, away, p1_home in ((t1, t2, True), (t2, t1, False)):
        g = match_game(home, away, start.to_pydatetime(), games, max_kickoff_diff_hours=36)
        if g is None:
            continue
        gid = str(g["game_id"])
        if gid in holdout:
            return None, "holdout_game_refused"
        if int(g["season"]) != SEASON:
            return None, "not_2026_season"
        return {"fixture_id": f["fixtureId"], "game_id": gid, "season": int(g["season"]), "week": int(g["week"]),
                "kickoff_utc": str(pd.Timestamp(g["kickoff_utc"])), "home_team": home, "away_team": away,
                "p1_is_home": p1_home}, "ok"
    return None, "no_schedule_match"


def fetch_fixtures(client: OddsPapiClient, tid: int, now: pd.Timestamp) -> list[dict]:
    try:
        return client.fixtures(tid, SEASON_START, now.strftime("%Y-%m-%dT%H:%M:%SZ"), status_id=2)
    except OddsPapiError as e:  # e.g. range too wide: fall back to one call per 9 days
        print(f"season-wide fixtures call failed ({e.code}); falling back to 9-day windows", flush=True)
    out, start = [], pd.Timestamp(SEASON_START)
    while start < now:
        end = min(start + pd.Timedelta(days=9), now)
        out += client.fixtures(tid, start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                               status_id=2)
        start = end
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="out/oddspapi")
    p.add_argument("--max-paid", type=int, default=20)
    p.add_argument("--floor", type=int, default=150)
    p.add_argument("--limit-fixtures", type=int, default=None, help="stop after this many history calls")
    p.add_argument("--bookmakers", default="pinnacle+30,pinnacle", help="Pinnacle slugs to try, in order")
    p.add_argument("--dry-run", action="store_true", help="free calls only: /account, nothing else")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"bookmaker": PINNACLE, "max_paid": a.max_paid, "floor": a.floor}
    guard = QuotaGuard(max_paid=a.max_paid, floor=a.floor)
    client = OddsPapiClient(guard=guard)
    rc = 0
    try:
        acct = client.account()
        summary["account_keys"] = sorted(acct.keys()) if isinstance(acct, dict) else str(type(acct))
        summary["used_start"], summary["limit"] = guard.used, guard.limit
        summary["account_numeric_fields"] = numeric_fields(acct) if isinstance(acct, dict) else {}
        print(f"account numeric fields: {summary['account_numeric_fields']}", flush=True)
        print(f"account: used {guard.used} of {guard.limit}; remaining {guard.remaining}", flush=True)
        if guard.used is None or guard.limit is None:
            raise QuotaExceeded("could not read used/limit from /account; stopping before any paid call "
                                f"(keys: {summary['account_keys']})")
        if a.dry_run:
            return 0

        games = load_games(include_holdout=True)  # holdout rows only to recognise and refuse them
        holdout = holdout_ids()
        tid = nfl_tournament_id(client.tournaments())
        fixtures = fetch_fixtures(client, tid, pd.Timestamp.now(tz="UTC"))
        defs = game_line_markets(client.markets())
        summary.update(tournament_id=tid, fixtures_listed=len(fixtures), market_defs=len(defs),
                       market_defs_by_type={m: sum(d.market == m for d in defs.values()) for m in ("spread", "total")},
                       periods=sorted({d.period for d in defs.values()}))
        print(f"NFL tournament {tid}; {len(fixtures)} settled fixtures; {len(defs)} full-game line markets", flush=True)

        mapped, reasons = [], {}
        for f in fixtures:
            g, why = map_fixture(f, games, holdout)
            reasons[why] = reasons.get(why, 0) + 1
            if g is not None:
                mapped.append(g)
        mapped.sort(key=lambda g: g["kickoff_utc"])
        summary["mapping"] = reasons
        print(f"mapping: {reasons}", flush=True)
        if a.limit_fixtures:
            mapped = mapped[:a.limit_fixtures]

        frames, per_game = [], {}
        slug = None
        client.account()  # free: the used count right before the first (free) history call
        used_before_history = guard.used
        for i, g in enumerate(mapped):
            if slug is None:  # the Pinnacle slug depends on the plan; try each candidate on the first fixture
                for cand in a.bookmakers.split(","):
                    try:
                        body = client.historical(g["fixture_id"], bookmakers=cand)
                    except OddsPapiError as e:
                        if e.status == 403:
                            print(f"bookmaker {cand}: 403 {e.code}", flush=True)
                            continue
                        raise
                    slug = cand
                    break
                if slug is None:
                    raise QuotaExceeded(f"no Pinnacle slug allowed on this plan (tried {a.bookmakers})")
                summary["bookmaker"] = slug
                print(f"using bookmaker slug {slug}", flush=True)
            else:
                body = client.historical(g["fixture_id"], bookmakers=slug)
            df = parse_history(body, defs, g, bookmaker=slug)
            frames.append(df)
            per_game[g["game_id"]] = len(df)
            if i == 0:  # probe: history must not have used quota
                before = used_before_history
                client.account()
                summary["probe"] = {"used_before": before, "used_after": guard.used}
                print(f"probe: used {before} -> {guard.used}", flush=True)
                if guard.used != before:
                    raise QuotaExceeded("history probe changed the used count; stopping")
            if (i + 1) % 20 == 0:
                print(f"history {i + 1}/{len(mapped)}", flush=True)
        ticks = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        summary.update(games_with_history=sum(n > 0 for n in per_game.values()), games_requested=len(per_game),
                       tick_rows=len(ticks))
        path = out / "pinnacle_ticks_2026.jsonl.gz"
        with gzip.open(path, "wt") as fh:
            for rec in ticks.astype(object).where(ticks.notna(), None).to_dict("records"):
                fh.write(json.dumps({k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in rec.items()})
                         + "\n")
        print(f"wrote {len(ticks)} tick rows for {summary['games_with_history']} games", flush=True)
    except QuotaExceeded as e:
        summary["stopped"] = str(e)
        print(f"STOPPED: {e}", flush=True)
        rc = 2
    finally:
        try:
            client.account()
        except Exception as e:  # noqa: BLE001
            print(f"final account read failed: {e}")
        summary.update(used_end=guard.used, paid_calls=guard.paid_calls, remaining_end=guard.remaining,
                       calls=[{k: v for k, v in c.items() if k != "params"} | {"endpoint": c["endpoint"]}
                              for c in guard.log][:5] + ([{"...": len(guard.log) - 5}] if len(guard.log) > 5 else []))
        (out / "backfill_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps({k: summary.get(k) for k in ("used_start", "used_end", "paid_calls", "remaining_end",
                                                       "games_with_history", "tick_rows", "stopped")}), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
