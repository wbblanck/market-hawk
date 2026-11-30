"""Main line, open and close from a book's change log (pre-registration 20261130-open-lines-01).

A change-log source (OddsPapi history) records every price change instead of polling, so the board at time t is
the latest record of each side with ``created_at_utc <= t``. A line is offered at t only if both sides' latest
records are active. The main line is the offered line whose devigged prices are closest to 50/50 (the locked
main-line rule; this source has no main-line flag), ties broken by lower overround, then lower line.

Input: one game's ticks with columns ``market`` (spread|total), ``line`` (home spread or total), ``selection``
(home/away or over/under), ``created_at_utc``, ``price`` (decimal), ``limit``, ``active``. :func:`orient` builds
these from raw OddsPapi rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDES = {"spread": ("home", "away"), "total": ("over", "under")}
CUTOFF = pd.Timedelta(minutes=15)
RECENT = pd.Timedelta(hours=24)


def orient(raw: pd.DataFrame, handicap_is_p1: bool = True) -> pd.DataFrame:
    """Raw OddsPapi tick rows -> market/line/selection rows.

    Totals: outcome 'Over'/'Under', line = handicap. Spreads: outcome '1' is participant 1, '2' participant 2.
    If ``handicap_is_p1`` the market handicap is participant 1's own spread; otherwise participant 2's. The home
    line is then derived from ``p1_is_home``. The orientation is checked against nflverse by the caller.
    """
    r = raw.copy()
    out = pd.DataFrame({"game_id": r["game_id"], "market": r["market"], "created_at_utc": r["created_at_utc"],
                        "price": r["price"].astype(float), "limit": r["limit"].astype(float),
                        "active": r["active"].fillna(False).astype(bool)})
    name = r["outcome_name"].astype(str).str.strip().str.lower()
    tot = r["market"].eq("total")
    out.loc[tot, "selection"] = name[tot].map({"over": "over", "under": "under"})
    out.loc[tot, "line"] = r.loc[tot, "handicap"].astype(float)
    sp = r["market"].eq("spread")
    is_p1 = name.eq("1")
    p1_home = r["p1_is_home"].astype(bool)
    h = r["handicap"].astype(float)
    p1_line = h if handicap_is_p1 else -h
    home_line = np.where(p1_home, p1_line, -p1_line)
    sel_home = (is_p1 & p1_home) | (~is_p1 & ~p1_home)
    out.loc[sp, "selection"] = np.where(sel_home[sp], "home", "away")
    out.loc[sp, "line"] = home_line[sp.to_numpy()]
    out = out[out["selection"].notna() & out["price"].gt(1.0)]
    return out.sort_values("created_at_utc", kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class Board:
    line: float          # home spread or total
    price_a: float       # decimal, home / over
    price_b: float       # decimal, away / under
    fair_a: float        # devigged probability of home / over
    limit_a: float | None
    limit_b: float | None
    overround: float

    def price(self, side_a: bool) -> float:
        return self.price_a if side_a else self.price_b

    def fair(self, side_a: bool) -> float:
        return self.fair_a if side_a else 1.0 - self.fair_a


def board_at(ticks: pd.DataFrame, market: str, t) -> pd.DataFrame:
    """Offered lines at t: one row per line with both sides' latest prices (only lines with both sides active)."""
    a, b = SIDES[market]
    q = ticks[(ticks["market"] == market) & (ticks["created_at_utc"] <= pd.Timestamp(t))]
    if q.empty:
        return pd.DataFrame()
    last = q.groupby(["line", "selection"], sort=False).tail(1).set_index(["line", "selection"])
    rows = []
    for line in sorted({ln for ln, _ in last.index}):
        if (line, a) not in last.index or (line, b) not in last.index:
            continue
        ra, rb = last.loc[(line, a)], last.loc[(line, b)]
        if not (bool(ra["active"]) and bool(rb["active"])):
            continue
        ia, ib = 1.0 / ra["price"], 1.0 / rb["price"]
        rows.append({"line": float(line), "price_a": float(ra["price"]), "price_b": float(rb["price"]),
                     "fair_a": ia / (ia + ib), "overround": ia + ib - 1.0,
                     "limit_a": _num(ra["limit"]), "limit_b": _num(rb["limit"])})
    return pd.DataFrame(rows)


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def main_line_at(ticks: pd.DataFrame, market: str, t) -> Board | None:
    b = board_at(ticks, market, t)
    if b.empty:
        return None
    b = b.assign(_bal=(b["fair_a"] - 0.5).abs()).sort_values(["_bal", "overround", "line"], kind="stable")
    r = b.iloc[0]
    return Board(float(r["line"]), float(r["price_a"]), float(r["price_b"]), float(r["fair_a"]),
                 r["limit_a"], r["limit_b"], float(r["overround"]))


def open_time(ticks: pd.DataFrame, market: str) -> pd.Timestamp | None:
    """Earliest record time at which the game has a main line in ``market`` (some line with both sides active).

    One pass over the records in time order, so it is linear in the number of records."""
    a, b = SIDES[market]
    q = ticks[ticks["market"] == market].sort_values("created_at_utc", kind="stable")
    state: dict[tuple[float, str], bool] = {}
    for t, grp in q.groupby("created_at_utc", sort=True):
        for line, sel, act in zip(grp["line"], grp["selection"], grp["active"]):
            state[(float(line), sel)] = bool(act)
        if any(state.get((ln, a)) and state.get((ln, b)) for ln, _ in state):
            return pd.Timestamp(t)
    return None


@dataclass(frozen=True)
class TickClose:
    board: Board | None
    cutoff_utc: pd.Timestamp
    last_change_utc: pd.Timestamp | None
    missing_reason: str | None


def close_at(ticks: pd.DataFrame, market: str, kickoff_utc) -> TickClose:
    """Main line at kickoff - 15 min. Missing when nothing is offered at the cutoff or the game has no record in the
    24 h before kickoff (a dead feed is not a close)."""
    ko = pd.Timestamp(kickoff_utc)
    cutoff = ko - CUTOFF
    q = ticks[(ticks["market"] == market) & (ticks["created_at_utc"] <= cutoff)]
    last = q["created_at_utc"].max() if not q.empty else None
    recent = ticks[(ticks["created_at_utc"] > ko - RECENT) & (ticks["created_at_utc"] <= ko)]
    if recent.empty:
        return TickClose(None, cutoff, last, "no_record_in_24h_before_kickoff")
    b = main_line_at(ticks, market, cutoff)
    if b is None:
        return TickClose(None, cutoff, last, "no_line_offered_at_cutoff")
    return TickClose(b, cutoff, last, None)


# ---------------------------------------------------------------- CLV-EV
SIGMA = {"spread": 13.5, "total": 13.1}


def close_implied_win_prob(market: str, side_a: bool, bet_line: float, close: Board,
                           sigma: float | None = None) -> float:
    """P(bet wins) implied by the close: a normal result distribution whose mean matches the close's devigged
    probability at the close main line, evaluated at the bet line. Approximate (ignores key numbers and pushes).

    Spread lines are the home spread (home -3 = home favoured by 3); home covers when margin + line > 0.
    """
    from scipy.stats import norm

    s = sigma or SIGMA[market]
    q = min(max(close.fair_a, 1e-6), 1 - 1e-6)
    if market == "total":
        mu = close.line + s * norm.ppf(q)          # P(T > L_c) = q
        p_over = 1.0 - norm.cdf((bet_line - mu) / s)
        return float(p_over if side_a else 1.0 - p_over)
    mu = -close.line + s * norm.ppf(q)             # P(M > -h_c) = q
    p_home = 1.0 - norm.cdf((-bet_line - mu) / s)
    return float(p_home if side_a else 1.0 - p_home)


def clv_ev(win_prob: float, decimal_price: float) -> float:
    """Expected return per unit staked at ``decimal_price`` if the close is right."""
    return float(win_prob * decimal_price - 1.0)


__all__ = ["Board", "TickClose", "board_at", "close_at", "close_implied_win_prob", "clv_ev", "main_line_at",
           "open_time", "orient"]
