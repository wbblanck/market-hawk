"""Best current price for a pick across sportsbooks and exchanges, after exchange fees (display only).

The picks page shows, under each paper pick, where the same side can be had most cheaply right now. It never changes the
pick, the DraftKings line it is graded on, or any record.

Only offers at the pick's own line or a better number are compared (a worse number at a longer price is a different bet).
A better number can carry a worse price, so offers are ranked by expected return per unit with win and push chances
from a *market-centred* distribution: the default margin and total distributions priced at the market line instead of the
model's number (``price_slate.py`` writes them to ``market_ladder.csv``). That values a half point through 3 or 7
properly without letting the model's own opinion pick the line.

Taker fees, checked 2026-12-22 (docs/results/experiments/exchange_shop_2026.md), are ``a * P * (1 - P)`` per $1 contract.
Sportsbook prices carry no separate fee.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

FEES = {"kalshi": 0.07, "prophetx": 0.025, "novig": 0.03}
FEES_CHECKED = "Dec 22, 2026"
#: Skip an exchange offer when the size showing is known and smaller than this many dollars of stake.
MIN_SIZE = 100.0
#: Offers must have the pick's own line or a better number, by at most this much. Further away is a different bet.
MAX_BETTER = 1.0
#: Only when nobody still has the pick's line or better: the nearest worse line, by at most this much.
MAX_WORSE = 2.0
#: Prices older than this when the page is built are not shown.
MAX_AGE = pd.Timedelta(hours=2)
NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "caesars": "Caesars", "bet365": "bet365",
         "fanatics": "Fanatics", "betrivers": "BetRivers", "hardrock": "Hard Rock", "kalshi": "Kalshi", "novig": "Novig",
         "prophetx": "ProphetX"}
_KALSHI_CODES = {"LA": "LAR", "JAX": "JAC"}
_ET = ZoneInfo("America/New_York")


def net_decimal(price: float, venue: str) -> float:
    """Decimal price after the venue's taker fee (unchanged at sportsbooks)."""
    a = FEES.get(venue, 0.0)
    p = 1.0 / price
    return 1.0 / (p + a * p * (1.0 - p))


def decimal(american: float) -> float:
    return 1 + american / 100 if american > 0 else 1 + 100 / -american


def american(price: float) -> int:
    """Decimal to the nearest whole American price (even money is +100)."""
    a = round((price - 1) * 100) if price >= 2 else round(-100 / (price - 1))
    return 100 if a == -100 else a


def edge_in_points(market: str, sel: str, line: float, own: float) -> float:
    """Points by which ``line`` is better for the bettor than the pick's ``own`` line (negative = worse)."""
    return own - line if market == "total" and sel == "over" else line - own


def expected(price: float, p_win: float, p_loss: float) -> float:
    return p_win * (price - 1) - p_loss


# ------------------------------------------------------------------ Kalshi
def kalshi_event_key(away: str, home: str, kickoff) -> str:
    """``26DEC24HOUPHI``: ET date plus Kalshi's own team codes, as in its event tickers."""
    d = pd.Timestamp(kickoff).tz_convert(_ET)
    return d.strftime("%y%b%d").upper() + _KALSHI_CODES.get(away, away) + _KALSHI_CODES.get(home, home)


def kalshi_quotes(events: Iterable[dict], games: Iterable[dict]) -> list[dict]:
    """Both sides of every open Kalshi spread and total market for ``games`` (``id, away, home, kick``)."""
    by_key = {kalshi_event_key(g["away"], g["home"], g["kick"]): g for g in games}
    out = []
    for ev in events:
        series, _, key = ev["event_ticker"].partition("-")
        g = by_key.get(key)
        market = {"KXNFLSPREAD": "spread", "KXNFLTOTAL": "total"}.get(series)
        if g is None or market is None:
            continue
        for m in ev.get("markets") or []:
            if m.get("status") != "active" or m.get("strike_type") != "greater" or m.get("floor_strike") is None:
                continue
            strike = float(m["floor_strike"])
            if market == "total":
                sides = (("over", strike), ("under", strike))
            else:
                team = m["ticker"].rsplit("-", 1)[1].rstrip("0123456789")
                if team == _KALSHI_CODES.get(g["home"], g["home"]):
                    sides = (("home", -strike), ("away", strike))
                elif team == _KALSHI_CODES.get(g["away"], g["away"]):
                    sides = (("away", -strike), ("home", strike))
                else:
                    continue
            # buying No at the ask fills against resting Yes bids, so its size is the Yes bid size
            asks = ((m.get("yes_ask_dollars"), m.get("yes_ask_size_fp")), (m.get("no_ask_dollars"), m.get("yes_bid_size_fp")))
            for (sel, line), (ask, contracts) in zip(sides, asks, strict=True):
                ask = float(ask or 0)
                if not 0 < ask < 1:
                    continue
                out.append({"game_id": g["id"], "market": market, "sel": sel, "line": line, "price": 1 / ask,
                            "venue": "kalshi", "size": float(contracts or 0) * ask})
    return out


# ------------------------------------------------------------------ choosing
def _chance(ladder: pd.DataFrame, game_id: str, market: str, sel: str, line: float):
    m = ladder[(ladder["game_id"] == game_id) & (ladder["market"] == market) & (ladder["selection"] == sel)
               & ((ladder["line"] - line).abs() < 1e-6)]
    return None if m.empty else (float(m["p_win"].iloc[0]), float(m["p_loss"].iloc[0]))


def best_offer(quotes: list[dict], ladder: pd.DataFrame, game_id: str, market: str, sel: str, line: float,
               odds: float) -> dict | None:
    """The best offer on the pick's side, or None when nothing usable was found.

    Only the pick's own line or a better number counts; if the market has moved off it everywhere, the nearest line left
    (``moved`` is then True). Returns the quote plus ``net`` (decimal price after fees), ``ev`` (expected return per unit at the market's own
    chances), ``gain`` (``ev`` minus that of the pick's own line and price) and ``n_venues`` compared.
    """
    base = _chance(ladder, game_id, market, sel, line)
    if base is None:
        return None
    own = expected(decimal(odds), *base)
    rated = []
    for q in quotes:
        if (q["game_id"], q["market"], q["sel"]) != (game_id, market, sel):
            continue
        pts = edge_in_points(market, sel, q["line"], line)
        if not -MAX_WORSE <= pts <= MAX_BETTER:
            continue
        if q.get("size") is not None and q["size"] < MIN_SIZE:
            continue
        ch = _chance(ladder, game_id, market, sel, q["line"])
        if ch is None or not math.isfinite(q["price"]) or q["price"] <= 1:
            continue
        net = net_decimal(q["price"], q["venue"])
        rated.append({**q, "net": net, "ev": expected(net, *ch), "pts": pts})
    if not rated:
        return None
    n_venues = len({q["venue"] for q in rated})
    nearest = max(q["pts"] for q in rated)
    moved = nearest < 0
    rated = [q for q in rated if (q["pts"] == nearest if moved else q["pts"] >= 0)]
    # ties go to a sportsbook, then by name, so the page does not flip between equal offers
    best = max(rated, key=lambda q: (round(q["ev"], 6), q["venue"] not in FEES, q["venue"]))
    return {**best, "gain": best["ev"] - own, "moved": moved, "n_venues": n_venues}
