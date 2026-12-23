"""Re-grade TabPFN's 2026 bets at the best price across US books (docs/methodology/preregistration_line_shop.md, 20261222-line-shop-01).

Fetches each game's price history from OddsPapi, keeps only the boards it needs in memory and prints aggregates. Runs in GitHub Actions.

    python scripts/experiments/line_shop_tabpfn.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import backfill_oddspapi as bf
import open_lines_test as ol
from nfl_market.data.games import load_games
from nfl_market.holdout import holdout_ids, is_holdout
from nfl_market.integrations.sharp import oddspapi as op
from nfl_market.markets.ticks import close_at, close_implied_win_prob, clv_ev, main_line_at, orient
from open_lines_tabpfn import TESTS

PIN = "pinnacle"
SHOPS = ("draftkings", "fanduel", "betmgm", "caesars", "bet365")
MAX_GAP = 2.0
MIN_BETS, B, SEED = 60, 10_000, 20261222


def choose(offers: dict, market: str, side_a: bool, pin_bet):
    """Best offer judged only by Pinnacle's board at the bet time -> (book, board) or None. Lines too far from Pinnacle's are ignored."""
    ok = {k: b for k, b in offers.items() if b is not None and abs(b.line - pin_bet.line) <= MAX_GAP}
    if not ok:
        return None
    k = max(ok, key=lambda x: clv_ev(close_implied_win_prob(market, side_a, ok[x].line, pin_bet), ok[x].price(side_a)))
    return k, ok[k]


def graded(market: str, side_a: bool, line: float, price: float, g) -> tuple[int, float]:
    d = (g.home_score - g.away_score + line) if market == "spread" else (g.home_score + g.away_score - line)
    r = int(np.sign(d)) * (1 if side_a else -1)
    return r, price - 1 if r > 0 else (-1.0 if r < 0 else 0.0)


def shop_rows(ticks: dict[str, pd.DataFrame], g, preds: dict[str, pd.Series], lead: pd.Timedelta, groups: dict[str, tuple] | None = None, prep=None) -> list[dict]:
    """One game, one bet time: every predictor's bets, plus both sides of the game with no model, at each venue.

    ``groups`` names sets of venues to shop across (default: all of them, as BEST). ``prep(venue, board, side_a)`` may return an adjusted board (fees) or None (not offered)."""
    ko, out = g["kickoff_utc"], []
    old, ol.OPEN_LEAD = ol.OPEN_LEAD, lead
    try:
        base = ol.game_rows(ticks[PIN], ko, preds)
    finally:
        ol.OPEN_LEAD = old
    for market in ("spread", "total"):
        rows = [r for r in base if r["market"] == market and r.get("bet_utc") is not None]
        close = close_at(ticks[PIN], market, ko).board
        if not rows or close is None:
            continue
        t = rows[0]["bet_utc"]
        pin = main_line_at(ticks[PIN], market, t)
        if pin is None:
            continue
        boards = {b: main_line_at(ticks[b], market, t) for b in ticks if b != PIN and not ticks[b].empty}
        bets = [(r["predictor"], r["selection"] in ("home", "over")) for r in rows if r.get("bet") is True]
        for who, side_a in bets + [("no model", True), ("no model", False)]:
            offers = {b: prep(b, o, side_a) if prep and o is not None else o for b, o in boards.items()}
            venues = {PIN: pin} | {b: o for b, o in offers.items() if o is not None and abs(o.line - pin.line) <= MAX_GAP}
            src = {}
            for name, members in (groups or {"BEST": tuple(offers)}).items():
                best = choose({b: o for b, o in offers.items() if b in members}, market, side_a, pin)
                if best:
                    src[name], venues[name] = best
            for v, o in venues.items():
                price = o.price(side_a)
                res, pnl = graded(market, side_a, o.line, price, g)
                better = (o.line - pin.line) * (1 if (market == "spread") == side_a else -1)  # points in the bettor's favour
                out.append({"market": market, "predictor": who, "venue": v, "price": price, "points": better, "res": res, "pnl": pnl,
                            "ev": clv_ev(close_implied_win_prob(market, side_a, o.line, close), price),
                            "from": src.get(v, v), "dropped": sum(o2 is not None and abs(o2.line - pin.line) > MAX_GAP for o2 in offers.values())})
    return out


def boot(d: pd.DataFrame, col: str, weeks: np.ndarray, idx: np.ndarray) -> np.ndarray:
    s = d.groupby("week")[col].sum().reindex(weeks, fill_value=0.0).to_numpy()
    n = d.groupby("week")[col].count().reindex(weeks, fill_value=0).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[idx].sum(1) / n[idx].sum(1)


def test(df: pd.DataFrame, tid: str, model: str) -> dict:
    d = df[(df.test == tid) & (df.market == "total") & (df.venue == "BEST")]
    m, nv = d[d.predictor == model], d[d.predictor == "naive"]
    r = {"id": tid, "model": model, "bets": len(m), "naive_bets": len(nv)}
    if m.empty or nv.empty:
        return r | {"p_family": 1.0}
    weeks = np.sort(d.week.unique())
    idx = np.random.default_rng(SEED).integers(0, len(weeks), size=(B, len(weeks)))
    bm, bn = boot(m, "ev", weeks, idx), boot(nv, "ev", weeks, idx)
    r |= {"ev": m.ev.mean(), "ev_lo95": np.nanquantile(bm, .05), "ev_hi95": np.nanquantile(bm, .95), "naive_ev": nv.ev.mean(),
          "diff_lo95": np.nanquantile(bm - bn, .05), "p_ev": np.mean(bm <= 0), "p_diff": np.mean(bm - bn <= 0)}
    return r | {"p_family": max(r["p_ev"], r["p_diff"])}


def allowed_books(client, fixture_id: str) -> tuple[list[str], dict]:
    ok, why = [], {}
    for b in (PIN, *SHOPS):
        try:
            body = client.historical(fixture_id, bookmakers=b)
            why[b] = "ok" if (body.get("bookmakers") or {}).get(b) else "ok, empty on probe game"
            ok.append(b)
        except op.OddsPapiError as e:
            why[b] = f"refused {e.status} {e.code}"
    return ok, why


def fetch(client, g: dict, books: list[str], defs: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(books), 3):
        group = books[i:i + 3]
        for attempt in range(3):
            try:
                body = client.historical(g["fixture_id"], bookmakers=",".join(group))
                break
            except Exception as e:  # noqa: BLE001  network or server hiccup; the message is not printed because it can hold the URL
                print(f"retry {g['game_id']} batch {i // 3}: {type(e).__name__}", flush=True)
                body = None
        for b in group if body else []:
            d = op.parse_history(body, defs, g, bookmaker=b)
            if d.empty:
                continue
            d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], utc=True)
            out[b] = orient(d[d.created_at_utc <= d.kickoff_utc], handicap_is_p1=True)
    return out


def main() -> int:
    op.MIN_INTERVAL["historical-odds"] = 3.5  # documented minimum is 3 s
    guard = op.QuotaGuard(max_paid=20, floor=150)
    client = op.OddsPapiClient(guard=guard)
    client.account()
    print(f"account: used {guard.used} of {guard.limit}", flush=True)
    sched = load_games(include_holdout=True)  # holdout rows only to recognise and refuse them
    fixtures = bf.fetch_fixtures(client, op.nfl_tournament_id(client.tournaments()), pd.Timestamp.now(tz="UTC"))
    defs = op.game_line_markets(client.markets())
    hold = holdout_ids()
    games = load_games()
    played = games[(games.season == 2026) & games.home_score.notna()].set_index("game_id")
    preds = {tid: pd.read_csv(csv).set_index("game_id") for tid, _, _, csv in TESTS}
    ridge = ol.ridge_v2_open_predictions(games)
    naive = {tid: ol.naive_predictions(games, played["kickoff_utc"] - lead) for tid, _, lead, _ in TESTS}
    todo = [m for m in (bf.map_fixture(f, sched, hold)[0] for f in fixtures) if m and m["game_id"] in played.index and m["game_id"] in preds["P1"].index]
    assert not is_holdout(pd.Series([m["game_id"] for m in todo])).any()
    client.account()  # after the paid lookups, so the probe sees only the history calls
    before = guard.used
    books, why = allowed_books(client, todo[0]["fixture_id"])
    client.account()
    print("books", why, f"| probe used {before} -> {guard.used}", flush=True)
    if guard.used - before > 0 or PIN not in books or len(books) < 2:
        print("STOPPED: probe used quota, or no Pinnacle or no shopping book")
        return 2

    rows, near, have = [], {b: [] for b in books}, {b: 0 for b in books}
    for i, m in enumerate(todo):
        ticks = fetch(client, m, books, defs)
        gid, g = m["game_id"], played.loc[m["game_id"]]
        for b in ticks:
            have[b] += 1
        if PIN not in ticks:
            continue
        pc = close_at(ticks[PIN], "spread", g["kickoff_utc"]).board
        for b in ticks:  # home/away orientation check against Pinnacle's close
            c = close_at(ticks[b], "spread", g["kickoff_utc"]).board
            if pc is not None and c is not None and abs(pc.line) >= 2:
                near[b].append(abs(c.line - pc.line) <= 1.5)
        for tid, model, lead, _ in TESTS:
            if gid not in preds[tid].index:
                continue
            p = {model: preds[tid].loc[gid], "naive": naive[tid].loc[gid]} | ({"ridge_v2_open": ridge.loc[gid]} if tid == "P1" else {})
            rows += [{"game_id": gid, "week": int(g["week"]), "test": tid, **r} for r in shop_rows(ticks, g, p, lead)]
        if (i + 1) % 20 == 0:
            print(f"games {i + 1}/{len(todo)}", flush=True)
    client.account()
    print(f"quota used now {guard.used}; paid calls {guard.paid_calls}")
    print("games with history", have)
    print("spread within 1.5 of Pinnacle's close", {b: f"{np.mean(v):.3f} of {len(v)}" for b, v in near.items() if v})
    df = pd.DataFrame(rows)
    print("dropped offers (>2 pts from Pinnacle), no-model rows:", df[(df.predictor == "no model") & (df.venue == PIN)].groupby(["test", "market"]).dropped.sum().to_dict())

    res = [test(df, tid, model) for tid, model, _, _ in TESTS]
    order, stop = sorted(res, key=lambda r: r["p_family"]), False
    for k, r in enumerate(order):
        r["holm"] = 0.05 / (len(res) - k)
        r["verdict"] = "insufficient data" if r["bets"] < MIN_BETS else ("pass" if not stop and r["p_family"] <= r["holm"] else "fail")
        stop = stop or r["verdict"] != "pass"
    print("RESULTS_JSON", json.dumps(res, default=float))

    tab = []
    for (tid, mk, who, v), d in df.groupby(["test", "market", "predictor", "venue"]):
        weeks = np.sort(d.week.unique())
        b = boot(d, "ev", weeks, np.random.default_rng(SEED).integers(0, len(weeks), size=(B, len(weeks))))
        tab.append({"test": tid, "market": mk, "predictor": who, "venue": v, "bets": len(d), "W-L-P": f"{(d.res > 0).sum()}-{(d.res < 0).sum()}-{(d.res == 0).sum()}",
                    "return %": 100 * d.pnl.mean(), "EV %": 100 * d.ev.mean(), "EV lo": 100 * np.nanquantile(b, .025), "EV hi": 100 * np.nanquantile(b, .975),
                    "points better": d.points.mean(), "avg price": d.price.mean()})
    print(ol.md(pd.DataFrame(tab)))
    bb = df[df.venue == "BEST"]
    print("best price came from", bb.groupby(["test", "market"])["from"].value_counts(normalize=True).round(3).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
