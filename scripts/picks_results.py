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

import picks_theme
from nfl_market.markets.bet_log import pnl_units, settle

FRESH_START = "<!--fresh-start-->"
FRESH_END = "<!--fresh-end-->"
RESULTS_START = "<!--results-start-->"
RESULTS_END = "<!--results-end-->"


def odds_txt(o: int) -> str:
    return f"+{o}" if o > 0 else f"{o}"


def spread_txt(home: str, away: str, line: float | None) -> str:
    return picks_theme.fmt_margin_spread(home, away, line)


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


#: Will, 2026-12-24: weather unders count as regular paper picks. Games kicking off from this date on are in the main record;
#: earlier ones were logged as a separate test and stay out of it, so the past record does not change after the fact.
WEATHER_UNDERS_COUNT_FROM = pd.Timestamp("2026-12-24", tz="America/New_York")
WEATHER_BACKTEST = "141-92-2 (60.5%)"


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
                                          "mkt_spread_odds", "fair_total", "mkt_total", "p_home", "explain")}
            slim["bets"] = [dict(b) for b in g["bets"]]
            slim["cand"] = [dict(c) for c in g.get("cand") or []]  # DraftKings prices per side, for the shadow tracker
            slim["wx_under"] = dict(g["wx_under"]) if g.get("wx_under") else None
            slim["watch"] = [dict(w) for w in g.get("watch") or []]
            slim["early_total"] = dict(g["early_total"]) if g.get("early_total") else None
            slim["blend_total"] = dict(g["blend_total"]) if g.get("blend_total") else None
            slim["teaser_leg"] = dict(g["teaser_leg"]) if g.get("teaser_leg") else None
            seen.setdefault(g["id"], []).append((saved, slim))
    games: dict[str, dict] = {}
    for gid, recs in seen.items():
        cutoff = pd.Timestamp(recs[0][1]["kick"]) - pd.Timedelta(minutes=15)
        ok = [r for r in recs if r[0] <= cutoff]
        games[gid] = dict((ok[-1] if ok else recs[0])[1])
        # early-totals test: the earliest pick saved before the cutoff, not the latest
        early = [r[1]["early_total"] for r in ok if r[1].get("early_total")]
        games[gid]["early_total"] = early[0] if early else None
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
        wx = None
        if g.get("wx_under"):
            b = g["wx_under"]
            res = settle("total", "under", b["line"], margin, total)
            wx = dict(b, result=res, pnl=pnl_units(res, b.get("stake", 1.0), b["odds"]), src="weather",
                      counted=pd.Timestamp(g["kick"]) >= WEATHER_UNDERS_COUNT_FROM)
            if wx["counted"]:
                bets.append(wx)
        wl = []
        for b in g.get("watch") or []:
            res = settle(b["market"], b["sel"], b.get("line"), margin, total)
            wl.append(dict(b, result=res, pnl=pnl_units(res, b.get("stake", 1.0), b["odds"])))
        et = None
        if g.get("early_total"):
            b = g["early_total"]
            res = settle("total", b["sel"], b["line"], margin, total)
            close = sc.at[gid, "total_line"] if "total_line" in sc.columns else None
            clv = None if close is None or pd.isna(close) else (float(close) - b["line"]) * (1 if b["sel"] == "over" else -1)
            et = dict(b, result=res, pnl=pnl_units(res, b.get("stake", 1.0), b["odds"]), close=close, clv=clv)
        bl = None
        if g.get("blend_total"):
            bl = dict(g["blend_total"], total=total)
            for key in ("blend_bet", "ridge_bet"):
                b = bl.get(key)
                if b:
                    res = settle("total", b["sel"], b["line"], margin, total)
                    bl[key] = dict(b, result=res, pnl=pnl_units(res, b.get("stake", 1.0), b["odds"]))
        tz = None
        if g.get("teaser_leg"):
            b = g["teaser_leg"]
            tz = dict(b, result=settle("spread", b["sel"], b["teased"], margin, total), week=int(gid.split("_")[1]), kick=g["kick"], id=gid)
        out.append(dict(g, home_score=hs, away_score=as_, margin=margin, total=total, graded_bets=bets, graded_wx=wx,
                        graded_watch=wl, graded_early=et, graded_blend=bl, graded_teaser=tz))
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
    ok = [r for r in rows if r.get("fair_home_spread") is not None and r.get("mkt_home_spread") is not None]
    me_model = [abs(r["margin"] - (-r["fair_home_spread"])) for r in ok]
    me_mkt = [abs(r["margin"] - (-r["mkt_home_spread"])) for r in ok]
    okt = [r for r in rows if r.get("fair_total") is not None and r.get("mkt_total") is not None]
    te_model = [abs(r["total"] - r["fair_total"]) for r in okt]
    te_mkt = [abs(r["total"] - r["mkt_total"]) for r in okt]
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return dict(w=w, l=l, p=p, units=units, staked=staked, n_bets=len(bets), n_games=len(rows),
                m_model=mean(me_model), m_mkt=mean(me_mkt), t_model=mean(te_model), t_mkt=mean(te_mkt))


def _dot(res: str) -> str:
    cls = {"win": "w", "loss": "", "push": "p"}[res]
    label = {"win": "Won", "loss": "Lost", "push": "Push"}[res]
    return f'<span class="dot {cls}" role="img" aria-label="{label}"></span><span class="fine">{label}</span>'


def _drv(ex: dict | None, which: str, sign: float) -> str:
    """Name and size of the model's biggest push in one direction (sign +1 or -1), or ''."""
    if not ex or which not in ex:
        return ""
    items = [(n, v) for n, v in ex[which].items() if n not in ("intercept", "prediction") and v * sign > 0.05]
    if not items:
        return ""
    n, v = max(items, key=lambda t: abs(t[1]))
    return f"{n.split(' (')[0].lower()} ({abs(v):.1f} points)"


CTX = None  # a matchup_context.Context, set by the page builders; when None the context line is skipped


def missed_html(b: dict, r: dict) -> str:
    """Plain-language note on a lost paper bet: what happened, who was closer, and how much to read into it."""
    h, a = r["home"], r["away"]
    ex = r.get("explain")
    p = b.get("p") or 0.0
    lines = []
    if b["market"] == "total":
        line, fair, act = b["line"], r.get("fair_total"), r["total"]
        over = b["sel"] == "over"
        lines.append(f"The game finished with {act:g} points, {abs(act - line):.1f} {'under' if act < line else 'over'} the {line:g} line.")
        if fair is not None:
            mc = abs(act - line) < abs(act - fair)
            lines.append(f"The model had {fair:.1f} ({abs(act - fair):.1f} off) and the market had {line:g} ({abs(act - line):.1f} off), so the {'market' if mc else 'model'} was closer.")
        if b.get("src") == "weather":
            lines.append(f"This pick came from the bad-weather rule, not the model. Unders on games like this went {WEATHER_BACKTEST} from 2018 to 2024, so about 4 in 10 lose.")
        d = None if b.get("src") == "weather" else _drv(ex, "total", 1 if over else -1)
        if d:
            lines.append(f"The biggest reason the model leaned {b['sel']} was {d}.")
    else:
        pick_home = b["sel"] == "home"
        team = h if pick_home else a
        act = r["margin"]
        lines.append(f"{team} {'lost' if (act < 0) == pick_home and act != 0 else 'did not cover'}: the final margin was {abs(act):g} for {h if act > 0 else a if act < 0 else 'neither side'}.")
        fair_m = None if r.get("fair_home_spread") is None else -r["fair_home_spread"]
        mk_m = None if r.get("mkt_home_spread") is None else -r["mkt_home_spread"]
        if fair_m is not None and mk_m is not None:
            mc = abs(act - mk_m) < abs(act - fair_m)
            lines.append(f"The model had the home margin at {fair_m:+.1f} ({abs(act - fair_m):.1f} off) and the market at {mk_m:+.1f} ({abs(act - mk_m):.1f} off), so the {'market' if mc else 'model'} was closer.")
        d = _drv(ex, "margin", 1 if pick_home else -1)
        if d:
            lines.append(f"The biggest reason the model liked {team} was {d}.")
    if CTX is not None:
        c = CTX.summary(a, h, pd.Timestamp(r["kick"]))
        if c:
            lines.append(c)
    if p:
        lines.append(f"The model gave this bet {p * 100:.0f}% to win, so it loses about {round((1 - p) * 10)} times in 10 even when the model is right. One loss is not a verdict.")
    title = "Why it lost" if b.get("src") == "weather" else "What the model missed"
    return f'<details class="missed"><summary>{title}</summary>' + "".join(f"<p>{html.escape(x)}</p>" for x in lines) + "</details>"


def _card(r: dict) -> str:
    ko = pd.Timestamp(r["kick"]).tz_convert("America/New_York").strftime("%a %b %-d")
    h, a = r["home"], r["away"]
    win_side = h if r["margin"] > 0 else a if r["margin"] < 0 else "Tie"
    lean = None
    if r.get("fair_home_spread") is not None and r.get("mkt_home_spread") is not None and abs(r["fair_home_spread"] - r["mkt_home_spread"]) >= 0.5:
        lean = "home" if r["fair_home_spread"] < r["mkt_home_spread"] else "away"
    out = [f'<article class="card">{picks_theme.matchup(a, h, lean)}<div class="ch"><span class="m">{a} @ {h}</span><span class="t">{ko} · Final {html.escape(final_span(r))}</span></div>']
    if r.get("mkt_home_spread") is not None:
        mdl = None if r.get("fair_home_spread") is None else -r["fair_home_spread"]
        out.append('<div class="mk"><div class="name">Spread</div>'
                   + picks_theme.strip("spread", mdl, -r["mkt_home_spread"], r["margin"], a, h)
                   + '<div class="vals">'
                   + (f'<span><i class="k d"></i>Model <b>{html.escape(spread_txt(h, a, r["fair_home_spread"]))}</b></span>' if mdl is not None else "")
                   + f'<span><i class="k m"></i>Market <b>{html.escape(spread_txt(h, a, r["mkt_home_spread"]))}</b></span>'
                   + f'<span><i class="k a"></i>Result <b>{html.escape(win_side)}{" by " + format(abs(r["margin"]), "g") if r["margin"] else ""}</b></span></div></div>')
    if r.get("mkt_total") is not None:
        out.append('<div class="mk"><div class="name">Total</div>'
                   + picks_theme.strip("total", r.get("fair_total"), r["mkt_total"], r["total"])
                   + '<div class="vals">'
                   + (f'<span><i class="k d"></i>Model <b>{r["fair_total"]:.1f}</b></span>' if r.get("fair_total") is not None else "")
                   + f'<span><i class="k m"></i>Market <b>{r["mkt_total"]:g}</b></span>'
                   + f'<span><i class="k a"></i>Result <b>{r["total"]:g}</b></span></div></div>')
    bl = [f'<div class="bet">{_dot(b["result"])} <span class="pick">{html.escape(pick_txt(b["market"], b["sel"], b.get("line"), h, a))}</span> '
          f'<span class="odds">{odds_txt(b["odds"])}</span><span class="odds">{b["pnl"]:+.2f}u</span>'
          f'{"<span class=meta>Weather under</span>" if b.get("src") == "weather" else ""}</div>' for b in r["graded_bets"]]
    lost = "".join(missed_html(b, r) for b in r["graded_bets"] if b["result"] == "loss")
    out.append('<div class="bets">' + ("".join(bl) if bl else '<span class="none">No paper bet on this game.</span>') + lost + "</div></article>")
    return "".join(out)


def weather_under_html(rows: list[dict]) -> str:
    """The weather unders on their own: the part inside the record above, and the earlier part that was a separate test."""
    wx = [(r, r["graded_wx"]) for r in rows if r.get("graded_wx")]
    head = ('<p class="fine"><b>Weather unders</b>: a 1-unit paper under on every game the bad-weather rule flags. '
            'They count in the record above for games from Dec 24, 2026 on. ')

    def part(counted: bool) -> str:
        bs = [(r, b) for r, b in wx if b["counted"] == counted]
        if not bs:
            return ""
        n = {k: sum(b["result"] == k for _, b in bs) for k in ("win", "loss", "push")}
        games = "; ".join(f'{r["away"]} @ {r["home"]} Under {b["line"]:g}: {b["result"]}' for r, b in bs)
        return f'{n["win"]}-{n["loss"]}-{n["push"]}, {sum(b["pnl"] for _, b in bs):+.2f} units ({html.escape(games)}). '

    now_, before = part(True), part(False)
    return (head + f'Counted so far: {now_ or "none settled yet. "}'
            + (f'Before that, as a separate test and not in the record above: {before}' if before else "")
            + f'Backtest 2018-2024: {WEATHER_BACKTEST}.</p>')


def watch_list_html(rows: list[dict]) -> str:
    """Separate record for the segment watch list (not part of the model's record above), by rule."""
    from nfl_market.markets.watch_list import RULES

    notes = [(r, b) for r in rows for b in r.get("graded_watch") or []]
    if not notes:
        return ('<p class="fine"><b>Watch list</b> (separate test, started Nov 29): a 1-unit paper note on every pick in a '
                'backtest pattern that did not pass the statistical checks. None settled yet.</p>')
    parts = []
    for rid, meta in RULES.items():
        bs = [b for _, b in notes if rid in b.get("rules", [])]
        if bs:
            w = sum(b["result"] == "win" for b in bs)
            l = sum(b["result"] == "loss" for b in bs)
            p = sum(b["result"] == "push" for b in bs)
            parts.append(f'{meta["label"]} {w}-{l}-{p} (backtest {meta["backtest"]})')
    w = sum(b["result"] == "win" for _, b in notes)
    l = sum(b["result"] == "loss" for _, b in notes)
    p = sum(b["result"] == "push" for _, b in notes)
    u = sum(b["pnl"] for _, b in notes)
    return (f'<p class="fine"><b>Watch list</b> (separate test, not in the record above): {w}-{l}-{p}, {u:+.2f} units. '
            f'{html.escape("; ".join(parts))}.</p>')


def early_totals_html(rows: list[dict]) -> str:
    """Separate record for the early-totals test: win/loss at the early price and closing-line value."""
    es = [(r, r["graded_early"]) for r in rows if r.get("graded_early")]
    if not es:
        return ''
    w = sum(b["result"] == "win" for _, b in es)
    l = sum(b["result"] == "loss" for _, b in es)
    p = sum(b["result"] == "push" for _, b in es)
    u = sum(b["pnl"] for _, b in es)
    clv = [b["clv"] for _, b in es if b.get("clv") is not None]
    clv_txt = ""
    if clv:
        clv_txt = (f' Line moved our way by {sum(clv) / len(clv):+.2f} points on average; better than the close on '
                   f'{sum(c > 0 for c in clv)} of {len(clv)}, worse on {sum(c < 0 for c in clv)}.')
    return (f'<p class="fine"><b>Early totals</b> (separate test, not in the record above): {w}-{l}-{p}, {u:+.2f} units.'
            f'{clv_txt} Stopped Nov 30: on 2026 Pinnacle lines the idea showed no edge (+0.01 points, 140 bets).</p>')


def _rec(bets: list[dict]) -> str:
    w = sum(b["result"] == "win" for b in bets)
    l = sum(b["result"] == "loss" for b in bets)
    p = sum(b["result"] == "push" for b in bets)
    return f'{w}-{l}-{p}, {sum(b["pnl"] for b in bets):+.2f} units'


def blend_html(rows: list[dict]) -> str:
    """Separate record for the totals-blend forward test (not part of the model's record above)."""
    bl = [r["graded_blend"] for r in rows if r.get("graded_blend")]
    head = ('<p class="fine"><b>Totals blend test</b> (separate, started Dec 10): does the average of ridge_v3 and xgb_v3 price '
            'totals better than ridge_v3 alone? Each model\'s own unblended total is compared with the final score on every game, '
            'and a 1-unit paper total goes on the model\'s side when it is 1+ point from the market total. ')
    if not bl:
        return head + 'None settled yet. Backtest 2015-24: blend 10.607 average miss vs ridge_v3 10.631, the market 10.444.</p>'
    miss = lambda k: sum(abs(b[k] - b["total"]) for b in bl) / len(bl)  # noqa: E731
    mk = sum(abs(b["line"] - b["total"]) for b in bl) / len(bl)
    bb = [b["blend_bet"] for b in bl if b.get("blend_bet")]
    rb = [b["ridge_bet"] for b in bl if b.get("ridge_bet")]
    txt = (f'{len(bl)} games settled. Average miss on the total, lower is better: blend {miss("raw_blend"):.2f} points, '
           f'ridge_v3 {miss("raw_ridge"):.2f}, market {mk:.2f}. ')
    txt += f'Blend bets {_rec(bb)}. ' if bb else 'No blend bets settled. '
    txt += f'Ridge_v3 bets under the same rule {_rec(rb)}. ' if rb else ''
    return head + txt + 'A few games say nothing; the plan is to read it once after week 18.</p>'


def teaser_html(rows: list[dict]) -> str:
    """Separate record for the six-point teaser tracker (not part of the model's record above)."""
    from nfl_market.markets import teasers

    legs = [r["graded_teaser"] for r in rows if r.get("graded_teaser")]
    head = ('<p class="fine"><b>Teasers</b> (separate test, started Dec 22): underdogs of +1.5 to +2.5 and favorites of -7.5 to -8.5, moved six points '
            f'our way in two-team teasers. Each leg has to win {teasers.BREAK_EVEN * 100:.1f}% to break even at {teasers.ODDS}, a price we assume rather than record. ')
    if not legs:
        return head + f'None settled yet. Backtest, 2015-2024 and 2026 through week 15: {teasers.BACKTEST}.</p>'
    n = lambda xs, k: sum(x == k for x in xs)  # noqa: E731
    lr = [x["result"] for x in legs]
    w, l, p = (n(lr, k) for k in ("win", "loss", "push"))
    txt = f'Legs {w}-{l}' + (f'-{p}' if p else '') + (f' ({100 * w / (w + l):.1f}%)' if w + l else '') + '. '
    pr = [teasers.settle_pair(a["result"], b["result"]) for a, b in teasers.pair_legs(legs)]
    if pr:
        u = sum(pnl_units(x, 1.0, teasers.ODDS) for x in pr)
        txt += (f'Two-team teasers, paired in kickoff order each week: {n(pr, "win")}-{n(pr, "loss")}' + (f'-{n(pr, "push")}' if n(pr, "push") else '')
                + f', {u:+.2f} units. ')
    return head + txt + f'Backtest legs: {teasers.BACKTEST}.</p>'


def _bet_detail(r: dict, b: dict) -> str:
    """One line for a dot on the Results chart: game, pick, price, outcome."""
    ko = pd.Timestamp(r["kick"]).tz_convert("America/New_York").strftime("%a %b %-d")
    h, a = r["home"], r["away"]
    pick = pick_txt(b["market"], b["sel"], b.get("line"), h, a)
    res = {"win": "Won", "loss": "Lost", "push": "Push"}[b["result"]]
    return (f'{a} @ {h} ({ko}, final {final_span(r)}) · {pick} at {odds_txt(b["odds"])} · {res} {b["pnl"]:+.2f}u')


def results_html(rows: list[dict], stamp: str) -> str:
    if not rows:
        return (f'{RESULTS_START}<section class="results"><h2>Results</h2>'
                '<p class="fine">No finished games yet. Results appear here after each game ends.</p></section>'
                f'{RESULTS_END}')
    s = summary(rows)
    chron = sorted(rows, key=lambda r: r["kick"])
    pts_ = [(f'{r["away"]}@{r["home"]}', b["pnl"], b["result"] == "win", _bet_detail(r, b)) for r in chron for b in r["graded_bets"]]
    sign = "+" if s["units"] >= 0 else "-"
    roi = f' ({s["units"] / s["staked"] * 100:+.0f}% of units staked)' if s["staked"] else ""
    acc = ""
    if s["m_model"] is not None and s["t_model"] is not None:
        acc = ('<p class="fine">Average miss over these games, lower is better. '
               f'Spread: model {s["m_model"]:.1f} pts, market {s["m_mkt"]:.1f} pts. '
               f'Total: model {s["t_model"]:.1f} pts, market {s["t_mkt"]:.1f} pts.</p>')
    weeks: dict[int, dict] = {}
    for r in rows:
        wk = int(r["id"].split("_")[1])
        w = weeks.setdefault(wk, dict(w=0, l=0, p=0, u=0.0, g=0))
        w["g"] += 1
        for b in r["graded_bets"]:
            w[{"win": "w", "loss": "l", "push": "p"}[b["result"]]] += 1
            w["u"] += b["pnl"]
    tiles = "".join(f'<div class="wk"><b>Week {k}</b><span>{v["w"]}-{v["l"]}-{v["p"]} · {v["u"]:+.2f}u · {v["g"]} games</span></div>'
                    for k, v in sorted(weeks.items(), reverse=True))
    head = (f'<div class="ledger"><div><div class="rec">{s["w"]}-{s["l"]}-{s["p"]}<small>W-L-P on {s["n_bets"]} paper bets</small></div>'
            f'<div class="units">{sign}{abs(s["units"]):.2f} units{roi}</div>'
            '<p class="fine">A handful of games cannot say anything about the model. Read this as a progress note.</p>' + acc + '</div>'
            f'<div>{picks_theme.ledger_svg(pts_)}</div></div><div class="weeks">{tiles}</div>')
    cards = "".join(_card(r) for r in rows)
    head += weather_under_html(rows) + watch_list_html(rows) + early_totals_html(rows) + blend_html(rows) + teaser_html(rows)
    return (f'{RESULTS_START}<section class="results"><h2>Results</h2>{head}'
            f'<details class="fin"><summary>Finished games ({s["n_games"]})</summary><div class="board">{cards}</div></details>'
            f'<p class="fine">Updated {html.escape(stamp.removeprefix("Updated ").rstrip("."))}. Final scores from nflverse. Bets are 1-unit paper stakes at the price recorded when the page was built.</p></section>{RESULTS_END}')


#: The page is static HTML, so ages are worked out in the browser from the two timestamps. A game counts as
#: "finished but not graded" 4 hours after kickoff; the refresh is called overdue after 4.5 days (the schedule is Sunday and
#: Wednesday, so the longest normal gap is 4 days).
FRESH_JS = """<script>(function(){
function ago(ms){var m=Math.floor(ms/60000);if(m<2)return'just now';if(m<120)return m+' min ago';var h=Math.floor(m/60);
if(h<48)return h+' hours ago';return Math.floor(h/24)+' days ago';}
function run(){var b=document.getElementById('fresh');if(!b)return;var now=Date.now(),r=Date.parse(b.dataset.refreshed),c=Date.parse(b.dataset.checked);
var ra=document.getElementById('fr-r'),ca=document.getElementById('fr-c');if(ra&&!isNaN(r))ra.textContent='('+ago(now-r)+')';
if(ca&&!isNaN(c))ca.textContent='('+ago(now-c)+')';
var msgs=[];if(!isNaN(r)&&now-r>4.5*864e5)msgs.push('The picks and odds on this page are '+Math.floor((now-r)/864e5)+' days old. A scheduled refresh was probably missed, so treat the lines and picks as out of date.');
var open=0;[].forEach.call(document.querySelectorAll('.card[data-kick]'),function(k){var f=k.querySelector('.final');
if(Date.parse(k.dataset.kick)+4*36e5<now&&f&&!f.textContent.trim())open++;});
if(open)msgs.push(open+(open===1?' game has':' games have')+' finished but the result is not on this page yet.');
var w=document.getElementById('fresh-warn');if(w){w.hidden=!msgs.length;w.textContent=msgs.join(' ');}}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',run);else run();setInterval(run,60000);})();</script>"""


def _et(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("America/New_York").strftime("%a %b %-d, %-I:%M %p ET")


def fresh_html(refreshed: pd.Timestamp, checked: pd.Timestamp, n_final: int) -> str:
    """Status bar under the page title: when the odds and picks were built and when results were last checked."""
    refreshed, checked = pd.Timestamp(refreshed), pd.Timestamp(checked)
    return (f'{FRESH_START}<p class="fine fresh" id="fresh" data-refreshed="{refreshed.isoformat()}" data-checked="{checked.isoformat()}">'
            f'Odds and picks refreshed <b>{_et(refreshed)}</b> <span id="fr-r"></span> &middot; '
            f'Results checked <b>{_et(checked)}</b> <span id="fr-c"></span> ({n_final} finished games graded)</p>'
            f'<p class="warn" id="fresh-warn" hidden></p>{FRESH_JS}{FRESH_END}')


def update_fresh(page: str, checked: pd.Timestamp, n_final: int) -> str:
    """Rewrite the status bar of a built page with a new "results checked" time; leaves the refresh time alone.

    A page built before the bar existed has no markers and is returned unchanged.
    """
    import re

    m = re.search(r'id="fresh" data-refreshed="([^"]+)"', page)
    if not m or FRESH_START not in page:
        return page
    bar = fresh_html(pd.Timestamp(m.group(1)), checked, n_final)
    return re.sub(re.escape(FRESH_START) + ".*?" + re.escape(FRESH_END), lambda _: bar, page, flags=re.S)


RESULTS_CSS = picks_theme.PAGE_CSS
