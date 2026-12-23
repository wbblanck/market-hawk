"""Re-grade TabPFN's 2026 bets with exchanges added, after fees (docs/methodology/preregistration_exchanges.md, 20261222-exchange-shop-01).

Runs in GitHub Actions (open-lines.yml, task `exchanges`). Prints aggregates only and stores nothing.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import backfill_oddspapi as bf
import line_shop_tabpfn as ls
import open_lines_test as ol
from nfl_market.data.games import load_games
from nfl_market.holdout import holdout_ids, is_holdout
from nfl_market.integrations.sharp import oddspapi as op
from nfl_market.markets.ticks import CUTOFF, close_at, main_line_at, open_time, orient
from open_lines_tabpfn import TESTS

PIN = ls.PIN
FEES = {"kalshi": 0.07, "prophetx": 0.025}   # taker fee = a * P * (1 - P) per $1 contract
MIN_SIZE = 100.0
GROUPS = {"BEST": (*ls.SHOPS, *FEES), "BOOKS": ls.SHOPS, "EXCHANGES": tuple(FEES)}
BATCHES = ((PIN, "draftkings", "fanduel"), ("betmgm", "caesars", "bet365"), ("kalshi",), ("prophetx",))
size_log: list[dict] = []


def net(price: float, a: float) -> float:
    """Decimal price after a fee of a*P*(1-P) per contract added to the cost."""
    p = 1.0 / price
    return 1.0 / (p + a * p * (1.0 - p))


def prep(venue: str, board, side_a: bool):
    if venue not in FEES:
        return board
    size = board.limit_a if side_a else board.limit_b
    size_log.append({"venue": venue, "size": size})
    if size is None or size < MIN_SIZE:
        return None
    return replace(board, price_a=net(board.price_a, FEES[venue]), price_b=net(board.price_b, FEES[venue]))


def thin(body: dict, book: str, times: list[pd.Timestamp]) -> dict:
    """Keep only each outcome's last record at or before each time. The board at those times is unchanged, and Kalshi's millions of records never reach pandas."""
    cut = [pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f+00:00") for t in times]  # same text format as the feed, so text order is time order
    mk = {}
    for mid, m in ((body.get("bookmakers") or {}).get(book) or {}).get("markets", {}).items():
        outs = {}
        for oid, o in (m.get("outcomes") or {}).items():
            last: list = [None] * len(cut)
            for r in (o.get("players") or {}).get("0") or []:
                c = r["createdAt"]
                for i, t in enumerate(cut):
                    if c <= t and (last[i] is None or c >= last[i]["createdAt"]):
                        last[i] = r
            keep = {id(r): r for r in last if r is not None}
            outs[oid] = {"players": {"0": sorted(keep.values(), key=lambda r: r["createdAt"])}}
        mk[mid] = {"outcomes": outs}
    return {"bookmakers": {book: {"markets": mk}}}


def call(client, g: dict, batch: tuple[str, ...]) -> dict | None:
    for _ in range(3):
        try:
            return client.historical(g["fixture_id"], bookmakers=",".join(batch))
        except Exception as e:  # noqa: BLE001  the message is not printed because it can hold the URL
            print(f"retry {g['game_id']} {batch[0]}: {type(e).__name__}", flush=True)
    return None


def fetch(client, g: dict, defs: dict) -> dict[str, pd.DataFrame]:
    ko, out, times = pd.Timestamp(g["kickoff_utc"]), {}, []
    for batch in BATCHES:
        body = call(client, g, batch)
        if body is None:
            continue
        for b in batch:
            if b != PIN and not times:
                return out  # no Pinnacle, nothing to compare with
            d = op.parse_history(body if b == PIN else thin(body, b, times), defs, g, bookmaker=b)
            if d.empty:
                continue
            d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], utc=True)
            out[b] = orient(d[d.created_at_utc <= ko], handicap_is_p1=True)
            if b == PIN:
                opens = [o for o in (open_time(out[b], m) for m in ("spread", "total")) if o is not None]
                times = sorted({max(o, ko - lead) for o in opens for _, _, lead, _ in TESTS} | {ko - CUTOFF})
    return out


def main() -> int:
    op.MIN_INTERVAL["historical-odds"] = 3.2  # documented minimum is 3 s
    guard = op.QuotaGuard(max_paid=5, floor=150)
    client = op.OddsPapiClient(guard=guard)
    client.account()
    print(f"account: used {guard.used} of {guard.limit}", flush=True)
    sched, hold = load_games(include_holdout=True), holdout_ids()  # holdout rows only to recognise and refuse them
    fixtures = bf.fetch_fixtures(client, op.nfl_tournament_id(client.tournaments()), pd.Timestamp.now(tz="UTC"))
    defs = op.game_line_markets(client.markets())
    games = load_games()
    played = games[(games.season == 2026) & games.home_score.notna()].set_index("game_id")
    preds = {tid: pd.read_csv(csv).set_index("game_id") for tid, _, _, csv in TESTS}
    naive = {tid: ol.naive_predictions(games, played["kickoff_utc"] - lead) for tid, _, lead, _ in TESTS}
    todo = [m for m in (bf.map_fixture(f, sched, hold)[0] for f in fixtures) if m and m["game_id"] in played.index and m["game_id"] in preds["P1"].index]
    assert not is_holdout(pd.Series([m["game_id"] for m in todo])).any()
    rows, near, have = [], {}, {}
    for i, m in enumerate(todo):
        ticks = fetch(client, m, defs)
        g = played.loc[m["game_id"]]
        for b in ticks:
            have[b] = have.get(b, 0) + 1
        if PIN not in ticks:
            continue
        pc = close_at(ticks[PIN], "spread", g["kickoff_utc"]).board
        for b in ticks:  # home/away check against Pinnacle's close
            c = main_line_at(ticks[b], "spread", g["kickoff_utc"] - CUTOFF)
            if pc is not None and c is not None and abs(pc.line) >= 2:
                near.setdefault(b, []).append(abs(c.line - pc.line) <= 1.5)
        for tid, model, lead, _ in TESTS:
            if m["game_id"] not in preds[tid].index:
                continue
            p = {model: preds[tid].loc[m["game_id"]], "naive": naive[tid].loc[m["game_id"]]}
            rows += [{"game_id": m["game_id"], "week": int(g["week"]), "test": tid, **r} for r in ls.shop_rows(ticks, g, p, lead, GROUPS, prep)]
        if (i + 1) % 20 == 0:
            print(f"games {i + 1}/{len(todo)}", flush=True)
    client.account()
    print(f"quota used now {guard.used}; paid calls {guard.paid_calls}")
    print("games with history", have)
    print("spread within 1.5 of Pinnacle's close", {b: f"{np.mean(v):.3f} of {len(v)}" for b, v in near.items()})
    z = pd.DataFrame(size_log)
    print("exchange size at the price: share with $100+, median $", {v: (round(float((d["size"] >= MIN_SIZE).mean()), 3), round(float(d["size"].median()))) for v, d in z.groupby("venue")})
    df = pd.DataFrame(rows)

    res = [ls.test(df, tid, model) for tid, model, _, _ in TESTS]
    stop = False
    for k, r in enumerate(sorted(res, key=lambda r: r["p_family"])):
        r["holm"] = 0.05 / (len(res) - k)
        r["verdict"] = "insufficient data" if r["bets"] < ls.MIN_BETS else ("pass" if not stop and r["p_family"] <= r["holm"] else "fail")
        stop = stop or r["verdict"] != "pass"
    print("RESULTS_JSON", json.dumps(res, default=float))
    tab = []
    for (tid, mk, who, v), d in df.groupby(["test", "market", "predictor", "venue"]):
        weeks = np.sort(d.week.unique())
        b = ls.boot(d, "ev", weeks, np.random.default_rng(ls.SEED).integers(0, len(weeks), size=(ls.B, len(weeks))))
        tab.append({"test": tid, "market": mk, "predictor": who, "venue": v, "bets": len(d), "W-L-P": f"{(d.res > 0).sum()}-{(d.res < 0).sum()}-{(d.res == 0).sum()}",
                    "return %": 100 * d.pnl.mean(), "EV %": 100 * d.ev.mean(), "EV lo": 100 * np.nanquantile(b, .025), "EV hi": 100 * np.nanquantile(b, .975),
                    "points better": d.points.mean(), "avg price": d.price.mean()})
    print(ol.md(pd.DataFrame(tab)))
    print("best price came from", df[df.venue == "BEST"].groupby(["test", "market"])["from"].value_counts(normalize=True).round(3).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
