"""Segment watch list: games that fall into a post-hoc segment from the 2026-11-29 segment search.

Will asked (2026-11-29) for future picks in the "worth watching" segments to be noted on the picks page. These
segments did NOT survive the pre-registered search (``docs/results/experiments/segment_search.md``): they were
picked after looking at all of 2015-2024, and about 15 such segments would look this consistent by chance. They
are tracked forward as 1-unit paper notes, kept apart from the model's bets, so a real record builds up.

Rules (fixed 2026-11-29; numbers are the 2015-2024 backtest against the nflverse line):

=================  ========================================================  ==========================
rule id            when                                                      note
=================  ========================================================  ==========================
``mnf_under``      Monday kickoff (US/Eastern)                               under, 57.5% (186 bets)
``bye_model``      either team has 13+ days of rest (off a bye)              model's spread side,
                                                                             57.4% (324)
``total49_away``   market total 49 or more                                   away team ATS, 56.3% (533)
``prime_under``    kickoff 7 PM ET or later                                  under, 55.6% (561)
=================  ========================================================  ==========================

A game can match several rules; two under rules on one game become one under note naming both.
"""
from __future__ import annotations

import pandas as pd

EASTERN = "America/New_York"

RULES: dict[str, dict] = {
    "mnf_under": dict(label="Monday night under", backtest="57.5% on 186 bets"),
    "bye_model": dict(label="Model's side, team off a bye", backtest="57.4% on 324 bets"),
    "total49_away": dict(label="Away team when the total is 49+", backtest="56.3% on 533 bets"),
    "prime_under": dict(label="Primetime under", backtest="55.6% on 561 bets"),
}


def _odds(cand: list[dict], market: str, sel: str, line: float | None, default: int) -> int:
    for c in cand or []:
        if c.get("market") == market and c.get("sel") == sel and c.get("line") is not None and line is not None \
                and abs(float(c["line"]) - float(line)) < 1e-9:
            return int(c["odds"])
    return default


def watch_picks(g: dict, home_rest: float | None = None, away_rest: float | None = None) -> list[dict]:
    """Watch-list notes for one picks-page game (keys: kick, mkt_home_spread, mkt_spread_odds, mkt_total,
    fair_home_spread, cand). ``mkt_home_spread`` is the home handicap (-3 = home favoured by 3)."""
    ko = pd.Timestamp(g["kick"]).tz_convert(EASTERN)
    hour = ko.hour + ko.minute / 60
    out: list[dict] = []
    total = g.get("mkt_total")
    hs = g.get("mkt_home_spread")
    unders = [r for r, hit in (("mnf_under", ko.day_name() == "Monday"), ("prime_under", hour >= 19)) if hit]
    if unders and total is not None:
        out.append(dict(rules=unders, market="total", sel="under", line=float(total),
                        odds=_odds(g.get("cand"), "total", "under", total, -110), stake=1.0))
    rests = [r for r in (home_rest, away_rest) if r is not None and not pd.isna(r)]
    fair = g.get("fair_home_spread")
    if rests and max(rests) >= 13 and fair is not None and hs is not None and fair != hs:
        sel = "home" if fair < hs else "away"
        line = float(hs) if sel == "home" else -float(hs)
        dflt = int(g.get("mkt_spread_odds") or -110) if sel == "home" else -110
        out.append(dict(rules=["bye_model"], market="spread", sel=sel, line=line,
                        odds=_odds(g.get("cand"), "spread", sel, line, dflt), stake=1.0))
    if total is not None and total >= 49 and hs is not None:
        line = -float(hs)
        if any(w["market"] == "spread" and w["sel"] == "away" for w in out):
            next(w for w in out if w["market"] == "spread")["rules"].append("total49_away")
        else:
            out.append(dict(rules=["total49_away"], market="spread", sel="away", line=line,
                            odds=_odds(g.get("cand"), "spread", "away", line, -110), stake=1.0))
    return out


def label(w: dict) -> str:
    return " + ".join(RULES[r]["label"] for r in w["rules"])
