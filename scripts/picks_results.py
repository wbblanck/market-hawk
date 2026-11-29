"""Settle the paper picks shown on the picks page and render a Results section.

The slate JSON files written by ``build_picks_page.py --json`` (one per page refresh, kept in
the shared picks folder) are the ledger: every game that was on the page, the model and market
numbers at that time, and the paper bets recorded for it. Final scores come from nflverse
``games.csv``. Paper bets only; nothing here places or suggests a wager.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import pandas as pd

from nfl_market.markets.bet_log import pnl_units, settle

RESULTS_START = "<!--results-start-->"
RESULTS_END = "<!--results-end-->"


def odds_txt(o: int) -> str:
    return f"+{o}" if o > 0 else f"{o}"


def spread_txt(home: str, away: str, line: float | None) -> str:
    if line is None or (isinstance(line, float) and math.isnan(line)):
        return "n/a"
    if line < 0:
        return f"{home} {round(line, 1):g}"
    if line > 0:
        return f"{away} -{abs(round(line, 1)):g}"
    return "PK"


def pick_txt(market: str, sel: str, line, home: str, away: str) -> str:
    if market == "total":
        return f"{sel.capitalize()} {line:g}"
    team = home if sel == "home" else away
    return f"{team} ML" if market == "moneyline" else f"{team} {line:+g}"


# ----------------------------------------------------------------------------- ledger
def _legacy(g: dict) -> dict:
    """Adapt the first hand-built slate file (week 12, Nov 25) to the current shape."""
    import re

    bets = []
    for b in g.get("bets", []):
        m = re.match(r"^(Over|Under) ([\d.]+)$", b["pick"])
        if m:
            market, sel, line = "total", m.group(1).lower(), float(m.group(2))
        else:
            t = re.match(r"^([A-Z]+) (ML|[+-][\d.]+)$", b["pick"])
            if not t:
                continue
            sel = "home" if t.group(1) == g["home"] else "away"
            market, line = ("moneyline", None) if t.group(2) == "ML" else ("spread", float(t.group(2)))
        bets.append(dict(market=market, sel=sel, line=line, odds=int(b["odds"]), p=b["p"] / 100,
                         ev=b["ev"] / 100, stake=b.get("stake", 1.0)))
    return dict(g, fair_home_spread=g.get("fair_spread"), mkt_home_spread=g.get("mkt_spread"),
                mkt_spread_odds=int(g["mkt_spread_odds"]), bets=bets)


def load_ledger(picks_dir: str | Path) -> dict[str, dict]:
    """game_id -> the slate record to settle.

    Per game, use the latest slate saved at least 15 minutes before kickoff (the last page the
    reader could have acted on); if every slate came later, use the earliest.
    """
    files = sorted(Path(picks_dir).glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name))
    seen: dict[str, list[tuple[pd.Timestamp, dict]]] = {}
    for f in files:
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        saved = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC")
        for g in data:
            if not isinstance(g, dict) or "id" not in g or "bets" not in g:
                continue
            if "fair_spread" in g:
                g = _legacy(g)
            slim = {k: g.get(k) for k in ("id", "away", "home", "kick", "fair_home_spread", "mkt_home_spread",
                                          "mkt_spread_odds", "fair_total", "mkt_total", "p_home")}
            slim["bets"] = [dict(b) for b in g["bets"]]
            seen.setdefault(g["id"], []).append((saved, slim))
    games: dict[str, dict] = {}
    for gid, recs in seen.items():
        cutoff = pd.Timestamp(recs[0][1]["kick"]) - pd.Timedelta(minutes=15)
        ok = [r for r in recs if r[0] <= cutoff]
        games[gid] = (ok[-1] if ok else recs[0])[1]
    return games


def grade(ledger: dict[str, dict], scores: pd.DataFrame) -> list[dict]:
    """Final games only, with settled bets. ``scores`` needs game_id, home_score, away_score."""
    sc = scores.set_index("game_id")
    out = []
    for gid, g in ledger.items():
        if gid not in sc.index or pd.isna(sc.at[gid, "home_score"]) or pd.isna(sc.at[gid, "away_score"]):
            continue
        hs, as_ = float(sc.at[gid, "home_score"]), float(sc.at[gid, "away_score"])
        margin, total = hs - as_, hs + as_
        bets = []
        for b in g["bets"]:
            res = settle(b["market"], b["sel"], b.get("line"), margin, total)
            bets.append(dict(b, result=res, pnl=pnl_units(res, b.get("stake", 1.0), b["odds"])))
        out.append(dict(g, home_score=hs, away_score=as_, margin=margin, total=total, graded_bets=bets))
    return sorted(out, key=lambda r: r["kick"], reverse=True)


# ----------------------------------------------------------------------------- html
def final_span(r: dict) -> str:
    return f'{r["away"]} {r["away_score"]:.0f}, {r["home"]} {r["home_score"]:.0f}'


def summary(rows: list[dict]) -> dict:
    bets = [b for r in rows for b in r["graded_bets"]]
    w = sum(b["result"] == "win" for b in bets)
    l = sum(b["result"] == "loss" for b in bets)
    p = sum(b["result"] == "push" for b in bets)
    staked = sum(b.get("stake", 1.0) for b in bets if b["result"] != "push")
    units = sum(b["pnl"] for b in bets)
    me_model = [abs(r["margin"] - (-r["fair_home_spread"])) for r in rows if r.get("fair_home_spread") is not None and r.get("mkt_home_spread") is not None]
    me_mkt = [abs(r["margin"] - (-r["mkt_home_spread"])) for r in rows if r.get("fair_home_spread") is not None and r.get("mkt_home_spread") is not None]
    te_model = [abs(r["total"] - r["fair_total"]) for r in rows if r.get("fair_total") is not None and r.get("mkt_total") is not None]
    te_mkt = [abs(r["total"] - r["mkt_total"]) for r in rows if r.get("fair_total") is not None and r.get("mkt_total") is not None]
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return dict(w=w, l=l, p=p, units=units, staked=staked, n_bets=len(bets), n_games=len(rows),
                m_model=mean(me_model), m_mkt=mean(me_mkt), t_model=mean(te_model), t_mkt=mean(te_mkt))


def _badge(res: str) -> str:
    return {"win": '<span class="badge win">Won</span>', "loss": '<span class="badge loss">Lost</span>',
            "push": '<span class="badge push">Push</span>'}[res]


def results_html(rows: list[dict], stamp: str) -> str:
    if not rows:
        return (f'{RESULTS_START}<section class="results"><h2>Results</h2>'
                '<p class="fine">No finished games yet. Results appear here after each game ends.</p></section>'
                f'{RESULTS_END}')
    s = summary(rows)
    sign = "+" if s["units"] >= 0 else "-"
    roi = f' ({s["units"] / s["staked"] * 100:+.0f}% on units staked)' if s["staked"] else ""
    head = (f'<p class="rsum"><b>Paper record: {s["w"]}-{s["l"]}-{s["p"]}</b> on {s["n_bets"]} bets, '
            f'<b>{sign}{abs(s["units"]):.2f} units</b>{roi}. {s["n_games"]} finished games shown. '
            'This is a tiny sample, so treat it as a progress note, not evidence about the model.</p>')
    acc = ""
    if s["m_model"] is not None and s["t_model"] is not None:
        acc = (f'<p class="rsum">Average miss across these games: <b>spread</b> model {s["m_model"]:.1f} pts vs market {s["m_mkt"]:.1f} pts; '
               f'<b>total</b> model {s["t_model"]:.1f} pts vs market {s["t_mkt"]:.1f} pts. Lower is better.</p>')
    cards = []
    for r in rows:
        ko = pd.Timestamp(r["kick"]).tz_convert("America/New_York").strftime("%a %b %-d")
        win_side = r["home"] if r["margin"] > 0 else r["away"] if r["margin"] < 0 else "Tie"
        lines = [f'<div class="rline"><span class="lab">Spread</span> model {spread_txt(r["home"], r["away"], r.get("fair_home_spread"))} · '
                 f'market {spread_txt(r["home"], r["away"], r.get("mkt_home_spread"))} · '
                 f'actual {win_side} by {abs(r["margin"]):g}</div>' if r["margin"] else
                 f'<div class="rline"><span class="lab">Spread</span> actual: tie</div>']
        if r.get("fair_total") is not None:
            lines.append(f'<div class="rline"><span class="lab">Total</span> model {r["fair_total"]:.1f} · market {r["mkt_total"]:g} · actual {r["total"]:g}</div>')
        bl = []
        for b in r["graded_bets"]:
            bl.append(f'<div class="rbet">{_badge(b["result"])} <b>{html.escape(pick_txt(b["market"], b["sel"], b.get("line"), r["home"], r["away"]))} {odds_txt(b["odds"])}</b>'
                      f' <span class="o">{b["pnl"]:+.2f}u</span></div>')
        if not bl:
            bl.append('<div class="rbet none">No paper bet on this game.</div>')
        cards.append(f'<div class="rcard"><div class="rhead"><b>{r["away"]} @ {r["home"]}</b>'
                     f'<span class="t">{ko} · Final {html.escape(final_span(r))}</span></div>{"".join(lines)}{"".join(bl)}</div>')
    return (f'{RESULTS_START}<section class="results"><h2>Results</h2>{head}{acc}'
            f'<div class="rgrid">{"".join(cards)}</div>'
            f'<p class="fine">Results updated {html.escape(stamp)}. Final scores from nflverse. Bets are 1 unit paper stakes at the price shown when recorded.</p></section>{RESULTS_END}')


RESULTS_CSS = """
.results h2{font-family:var(--display);font-size:1.2rem;margin:0 0 6px}
.rsum{margin:4px 0;max-width:80ch}
.rgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;margin:10px 0}
.rcard{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.rhead{display:flex;flex-direction:column;gap:2px;margin-bottom:6px}
.rline{font-size:.85rem;color:var(--muted)}.rline .lab{display:inline-block;min-width:3.6em;font-weight:600;color:var(--fg)}
.rbet{margin-top:6px;font-size:.9rem}
.badge{display:inline-block;font-size:.72rem;font-weight:600;padding:1px 7px;border-radius:99px;margin-right:4px}
.badge.win{background:var(--accent);color:var(--surface)}.badge.loss{background:var(--gap);color:var(--surface)}.badge.push{background:var(--line);color:var(--fg)}
.final{display:block;color:var(--accent);font-weight:600;font-size:.85rem}
"""
