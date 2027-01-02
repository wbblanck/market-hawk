"""Score the weekly shadow ledger and render the "Model race" tab of the picks page.

Will, 2026-12-10: paper-track ``tabpfn_v2_wk`` on over/unders only and ``blend_rx3`` on point spreads only for the
rest of 2026, shadow-track every other model, and read all of them once at the end of the season.

Inputs: the shadow files written by ``shadow_track.py`` (per game, every model's raw margin and total) and the
slate ledger the picks page already keeps (the DraftKings spread, total and prices at the last refresh before
kickoff, via ``picks_results.load_ledger``). Final scores come from nflverse. For each game and model the bet is one
unit on the model's side of the page's line (spread: home if predicted home margin + home spread > 0; total: over if
the predicted total is above the line), at the quoted price (-110 if the slate had none), pushes refunded, **every
game, no minimum edge**: the same rule as the backtests, so the live numbers are comparable to them. A model that
equals the line gets no bet on that game. Paper only; nothing here places a wager.

    python scripts/shadow_results.py [--picks-dir ...] [--shadow-dir ...]      # season-end table to stdout
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd

import picks_results as pr
import picks_theme
from nfl_market.markets.bet_log import pnl_units, settle

RACE_START = "<!--race-start-->"
RACE_END = "<!--race-end-->"
TOTAL_MODEL = "tabpfn_v2_wk"
SPREAD_MODEL = "blend_rx3"
SHADOW_DIR = "/mnt/project-files/market-hawk/picks/shadow"
#: shown in the shadow table, in this order (plain names, grouped)
ORDER = ["ridge_v3", "ridge_v3_int", "ridge_v2", "ridge_v1", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep", "xgb_v2",
         "xgb_v1", "blend_rx3", "blend_rx2", "blend_rxe3", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "constant_v1", "tabpfn_v2",
         "tabpfn_v2_wk", "c1", "c2", "c3", "c4", "c5", "c6", "c1w", "c2w", "c3w", "c6w", "tft_v1", "xgb_v3_huber_35"]

RACE_CSS = """
.tabs{display:flex;gap:6px;border-bottom:2px solid var(--ink);padding-bottom:0}
.tabs button{font:inherit;font-size:.92rem;font-weight:600;border:1px solid var(--line);border-bottom:none;background:var(--chip);color:var(--ink);
padding:8px 16px;border-radius:8px 8px 0 0;cursor:pointer;min-height:40px}
.tabs button[aria-selected="true"]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tabs button:focus-visible{outline:2px solid var(--model);outline-offset:2px}
.tabpane[hidden]{display:none}
.tabpane>*{min-width:0}
.tabpane{display:grid;gap:22px;min-width:0}
.race{display:grid;gap:14px;grid-template-columns:minmax(0,1fr)}
.race>*{min-width:0}
.race .two{display:grid;grid-template-columns:1fr;gap:14px}
@media (min-width:900px){.race .two{grid-template-columns:1fr 1fr}}
.race .panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;box-shadow:var(--shadow);min-width:0}
.race .panel h3{font-family:var(--display);font-size:1.15rem;margin:0}
.race .panel .rec{font-family:var(--display);font-size:2rem;font-weight:600;line-height:1.1;margin-top:6px}
.race .panel .rec small{font-family:var(--mono);font-size:.7rem;color:var(--muted);margin-left:8px;font-weight:400}
.race table{border-collapse:collapse;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums}
.race th,.race td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line)}
.race th{font-family:var(--mono);font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:500}
.race .num{text-align:right;white-space:nowrap}
.race .won{color:var(--ok);font-weight:600}.race .lost{color:var(--model);font-weight:600}
.race .scroll{overflow-x:auto}
"""

TAB_JS = """
(function(){var tabs=[].slice.call(document.querySelectorAll('.tabs button[data-tab]'));
function show(n){tabs.forEach(function(b){var on=b.dataset.tab===n;b.setAttribute('aria-selected',on?'true':'false');
var p=document.getElementById('tab-'+b.dataset.tab);if(p)p.hidden=!on;});}
tabs.forEach(function(b){b.addEventListener('click',function(){show(b.dataset.tab);try{history.replaceState(null,'','#'+b.dataset.tab)}catch(e){}});});
var h=(location.hash||'').slice(1);if(h==='race')show('race');})();
"""


BASELINE = ROOT / "docs" / "results" / "shadow_baseline_2026_wk1_13.csv"


def baseline() -> dict[tuple[str, str], dict]:
    """Weeks 1-13 of 2026 (193 finished games, nflverse closing line and price, no minimum edge): the backtest record per model and market.

    Written once from scripts/experiments/by_year_table.py output; these are walk-forward numbers on finished games, not part of the live tracker.
    """
    if not BASELINE.exists():
        return {}
    b = pd.read_csv(BASELINE)
    return {(r.model, r.kind): dict(w=int(r.w), l=int(r.l), p=int(r.p), roi=float(r.roi) / 100.0) for r in b.itertuples(index=False)}


# ----------------------------------------------------------------------------- ledgers
def load_shadow(shadow_dir: str | Path) -> dict[str, dict]:
    """game_id -> {model: {margin, total}} from the latest shadow file made at least 15 minutes before kickoff."""
    out: dict[str, tuple[pd.Timestamp, dict]] = {}
    for f in sorted(Path(shadow_dir).glob("shadow_*.json")):
        try:
            d = json.loads(f.read_text())
            t = pd.Timestamp(d["as_of"])
        except (OSError, ValueError, KeyError):
            continue
        for g in d.get("games", []):
            if t > pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15):
                continue
            if g["id"] not in out or t >= out[g["id"]][0]:
                out[g["id"]] = (t, g["preds"])
    return {k: v[1] for k, v in out.items()}


def _price(cand, market: str, sel: str, line) -> int:
    for c in cand or []:
        if c.get("market") == market and c.get("sel") == sel and c.get("line") is not None and math.isclose(float(c["line"]), float(line)):
            return int(c["odds"])
    return -110


def pick(row: dict, model: str, kind: str) -> dict | None:
    """The model's bet on this game for ``kind`` ('spread' or 'total'), or None (no line, no prediction, or equal to the line)."""
    p = row["preds"].get(model)
    if not p:
        return None
    cand = row.get("cand")
    if kind == "spread":
        hs, pm = row.get("mkt_home_spread"), p.get("margin")
        if hs is None or pm is None or math.isclose(pm + hs, 0.0):
            return None
        sel = "home" if pm + hs > 0 else "away"
        line = hs if sel == "home" else -hs
        return dict(market="spread", sel=sel, line=line, odds=_price(cand, "spread", sel, line), stake=1.0, model_value=pm)
    tl, pt = row.get("mkt_total"), p.get("total")
    if tl is None or pt is None or math.isclose(pt, tl):
        return None
    sel = "over" if pt > tl else "under"
    return dict(market="total", sel=sel, line=tl, odds=_price(cand, "total", sel, tl), stake=1.0, model_value=pt)


def load_rows(picks_dir: str, shadow_dir: str, scores: pd.DataFrame) -> list[dict]:
    """One row per tracked game (final or not): kick, teams, lines, every model's numbers, the final score when known."""
    shadow = load_shadow(shadow_dir)
    ledger = pr.load_ledger(picks_dir)
    sc = scores.set_index("game_id")
    rows = []
    for gid, preds in shadow.items():
        g = ledger.get(gid)
        if not g:
            continue
        r = dict(id=gid, kick=g["kick"], away=g["away"], home=g["home"], mkt_home_spread=g.get("mkt_home_spread"),
                 mkt_total=g.get("mkt_total"), cand=g.get("cand"), preds=preds, final=False)
        if gid in sc.index and pd.notna(sc.at[gid, "home_score"]) and pd.notna(sc.at[gid, "away_score"]):
            hs, as_ = float(sc.at[gid, "home_score"]), float(sc.at[gid, "away_score"])
            r.update(final=True, home_score=hs, away_score=as_, margin=hs - as_, total=hs + as_)
        rows.append(r)
    return sorted(rows, key=lambda r: r["kick"])


def graded(row: dict, model: str, kind: str) -> dict | None:
    b = pick(row, model, kind)
    if b is None or not row["final"]:
        return b
    res = settle(b["market"], b["sel"], b["line"], row["margin"], row["total"])
    return dict(b, result=res, pnl=pnl_units(res, b["stake"], b["odds"]))


def record(rows: list[dict], model: str, kind: str) -> dict:
    bets = [b for r in rows if r["final"] and (b := graded(r, model, kind))]
    w = sum(b["result"] == "win" for b in bets)
    l = sum(b["result"] == "loss" for b in bets)
    p = sum(b["result"] == "push" for b in bets)
    units = sum(b["pnl"] for b in bets)
    staked = sum(b["stake"] for b in bets if b["result"] != "push")
    return dict(w=w, l=l, p=p, units=units, roi=(units / staked if staked else None), n=len(bets))


# ----------------------------------------------------------------------------- html
def _pick_txt(r: dict, b: dict | None, kind: str) -> str:
    if b is None:
        return "no pick"
    if kind == "total":
        return f'{b["sel"].capitalize()} {b["line"]:g}'
    team = r["home"] if b["sel"] == "home" else r["away"]
    return f'{team} {b["line"]:+g}'


def _odds(o: int) -> str:
    return f"+{o}" if o > 0 else f"{o}"


def _panel(rows: list[dict], model: str, kind: str, title: str, blurb: str) -> str:
    rec = record(rows, model, kind)
    done = [(r, graded(r, model, kind)) for r in rows if r["final"]]
    pts = [(f'{r["away"]}@{r["home"]}', b["pnl"], b["result"] == "win",
            f'{r["away"]} @ {r["home"]} (final {r["away_score"]:.0f}-{r["home_score"]:.0f}) · {_pick_txt(r, b, kind)} at {_odds(b["odds"])} · '
            f'{ {"win": "Won", "loss": "Lost", "push": "Push"}[b["result"]] } {b["pnl"]:+.2f}u')
           for r, b in done if b]
    if rec["n"]:
        sign = "+" if rec["units"] >= 0 else "-"
        roi = f' ({rec["roi"] * 100:+.0f}% of units staked)' if rec["roi"] is not None else ""
        head = (f'<div class="rec">{rec["w"]}-{rec["l"]}-{rec["p"]}<small>W-L-P, {rec["n"]} games</small></div>'
                f'<p>{sign}{abs(rec["units"]):.2f} units{roi}</p>')
    else:
        head = '<div class="rec">0-0-0<small>nothing settled yet</small></div>'
    chart = f'<div>{picks_theme.ledger_svg(pts)}</div>' if pts else ""
    return f'<div class="panel"><h3>{html.escape(title)}</h3><p class="fine">{blurb}</p>{head}{chart}</div>'


def _upcoming_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        ko = pd.Timestamp(r["kick"]).tz_convert("America/New_York").strftime("%a %b %-d, %-I:%M %p")
        cells = []
        for model, kind in ((TOTAL_MODEL, "total"), (SPREAD_MODEL, "spread")):
            b = graded(r, model, kind)
            txt = f'{_pick_txt(r, b, kind)} {_odds(b["odds"])}' if b else "no pick"
            if b and r["final"]:
                cls = {"win": "won", "loss": "lost", "push": ""}[b["result"]]
                txt += f' <span class="{cls}">{ {"win": "Won", "loss": "Lost", "push": "Push"}[b["result"]] }</span>'
            cells.append(f"<td>{txt}</td>")
        fin = f'{r["away_score"]:.0f}-{r["home_score"]:.0f}' if r["final"] else ""
        body.append(f'<tr><td>{html.escape(r["away"])} @ {html.escape(r["home"])}<br><span class="fine">{ko}</span></td>'
                    f'{cells[0]}{cells[1]}<td class="num">{fin}</td></tr>')
    if not body:
        return '<p class="fine">No tracked games yet. They appear here after the next picks refresh.</p>'
    return ('<div class="scroll"><table><thead><tr><th>Game</th><th>Over/under (TabPFN weekly)</th><th>Spread (blend)</th><th class="num">Final</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _cell(rec: dict | None) -> str:
    if not rec or (rec.get("n") == 0):
        return '<td class="num">-</td>'
    roi = "" if rec.get("roi") is None else " (%+.1f%%)" % (rec["roi"] * 100)
    return f'<td class="num">{rec["w"]}-{rec["l"]}{"-%d" % rec["p"] if rec["p"] else ""}{roi}</td>'


def _season(season: tuple[pd.DataFrame, int] | None, model: str, kind: str) -> dict | None:
    """The model's 2026 record weeks 1 to N on the nflverse closing line (scorecard_live), or None."""
    if season is None:
        return None
    d, _ = season
    r = d[(d.model == model) & (d.period == "y2026")]
    if r.empty or pd.isna(r.iloc[0][f"{kind}_w"]):
        return None
    r = r.iloc[0]
    return dict(w=int(r[f"{kind}_w"]), l=int(r[f"{kind}_l"]), p=int(r[f"{kind}_p"]), roi=float(r[f"{kind}_roi"]) / 100.0, n=int(r[f"{kind}_w"] + r[f"{kind}_l"] + r[f"{kind}_p"]))


def _shadow_table(rows: list[dict], season: tuple[pd.DataFrame, int] | None = None) -> str:
    """Every tracked model. With ``season`` (scorecard_live): one record per market for weeks 1-N on the nflverse line, then the live test on the page's DraftKings line."""
    base = baseline()
    models = [m for m in ORDER if any(m in r["preds"] for r in rows) or (m, "total") in base or (m, "spread") in base]
    models += sorted({m for r in rows for m in r["preds"]} - set(models))  # a model added to the shadow list later still shows up
    if season is not None:  # one small table per market so it fits a phone: weeks 1-N, then the live test
        last = season[1]
        out = []
        for kind, title in (("total", "Over/under"), ("spread", "Point spread")):
            body = []
            for m in models:
                a, b = _season(season, m, kind), record(rows, m, kind)
                if a is None and not b["n"]:
                    continue
                body.append(f'<tr><td>{html.escape(m)}</td>{_cell(a)}{_cell(b)}</tr>')
            out.append(f'<h4>{title}</h4><div class="scroll"><table><thead><tr><th>Model</th><th class="num">Weeks 1-{last}</th><th class="num">Live test</th></tr></thead>'
                       f'<tbody>{"".join(body)}</tbody></table></div>')
        return "".join(out)
    body = []
    for m in models:
        cells = "".join(_cell(base.get((m, k))) + _cell(record(rows, m, k)) for k in ("total", "spread"))
        body.append(f'<tr><td>{html.escape(m)}</td>{cells}</tr>')
    head = ('<th>Model</th><th class="num">Over/under wk 1-13</th><th class="num">Over/under live</th>'
            '<th class="num">Spread wk 1-13</th><th class="num">Spread live</th>')
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def race_html(rows: list[dict], stamp: str = "", season: tuple[pd.DataFrame, int] | None = None, tuesday: str = "") -> str:
    """``tuesday`` = the Tuesday tracker's section (``tuesday_track.section``), shown above the shadow table.
    ``season`` = (scorecard_live.live_scorecard result): the table then shows each model's whole 2026 record through the last finished week."""
    n_final = sum(r["final"] for r in rows)
    intro = (
        '<h2>Model race</h2>'
        '<p class="sub" style="max-width:70ch">A separate paper test for the rest of 2026, started Dec 10. Over/unders follow the TabPFN model refit weekly '
        '(<b>tabpfn_v2_wk</b>). Point spreads follow the equal-weight blend of ridge_v3 and xgb_v3 (<b>blend_rx3</b>). Every other model is only '
        'shadow-tracked: its numbers are saved before each kickoff and it is scored the same way, to be read at the end of the season. '
        'The picks on the Picks tab and their record are untouched.</p>'
        '<p class="fine">Rule for every model: 1 unit on the model\'s side of the DraftKings line shown on the page at the last refresh before kickoff, '
        'every game, no minimum edge (the same rule as the backtests), pushes refunded. Weather-flagged games are included here, because this '
        'test is of the models as they are. Small samples say very little, and the season-end read is the one that counts.</p>')
    panels = ('<div class="two">'
              + _panel(rows, TOTAL_MODEL, "total", "Over/under: tabpfn_v2_wk",
                       'TabPFN v2 refit before each week on the previous 8 seasons plus this season\'s finished games.')
              + _panel(rows, SPREAD_MODEL, "spread", "Point spread: blend_rx3",
                       'Average of the ridge_v3 and xgb_v3 predicted margins.')
              + '</div>')
    bl = baseline()
    if season is not None:
        t, sp, last = _season(season, TOTAL_MODEL, "total"), _season(season, SPREAD_MODEL, "spread"), season[1]
        scope = f"weeks 1-{last}"
    else:
        t, sp, last = bl.get((TOTAL_MODEL, "total")), bl.get((SPREAD_MODEL, "spread")), 13
        scope = "weeks 1-13"
    base = (f'<p class="fine">For reference, {scope} of 2026 on the nflverse closing lines (the first 13 weeks are a finished-games backtest, not part of this tracker): '
            f'{TOTAL_MODEL} {t["w"]}-{t["l"]} on over/unders and {SPREAD_MODEL} {sp["w"]}-{sp["l"]}-{sp["p"]} on spreads. Every model\'s record is in the table below.</p>'
            if t and sp else "")
    ordered = [r for r in rows if not r["final"]] + [r for r in reversed(rows) if r["final"]]
    games = f'<h3 style="font-family:var(--display);margin:6px 0 0">Tracked games</h3>{_upcoming_table(ordered)}'
    if season is not None:
        how = (f'Each cell is wins-losses with the return per unit staked (pushes as a third number when there were any). The "Weeks 1-{season[1]}" column is each model\'s whole 2026 record: '
               'weeks 1-13 are a backtest of finished games, and every week since is added once all of its games are final. All of it is scored on the nflverse closing line, so the weeks add up. '
               f'The "Live test" column is only the live test (week 14 on, {n_final} games settled so far), scored on the DraftKings line the page showed before kickoff, so it differs a little from the other column. ')
    else:
        how = ('Each cell is W-L with ROI (pushes added as a third number when there were any). "wk 1-13" is the finished-games record for weeks 1-13 of 2026 (193 games, nflverse closing line and price, a backtest, not part of the live test); '
               f'"live" starts with week 14 and uses the page\'s DraftKings line. {n_final} live games settled. ')
    shadow = ('<details class="fin"><summary>All shadow-tracked models (read at season end)</summary>'
              f'<p class="fine">{how}Same bet rule for every row: 1 unit, every game, no minimum edge. Combination rows are equal-weight averages: c1 = ridge_v3 + xgb_v3 + tabpfn_v2, '
              'c2 = xgb_v3 + tabpfn_v2, c3 = ridge_v3 + tabpfn_v2, c4 = three xgb_v3 variants, c5 = c4 + ridge_v3, c6 = c5 + tabpfn_v2; a trailing w uses the weekly TabPFN. '
              'tabpfn_v2 is one fit on 2017-2024. Some models give only a spread or only a total. '
              'tft_v1 (a small Temporal Fusion Transformer) and xgb_v3_huber_35 (xgb_v3_huber on the newer xgboost 3.5) joined on Dec 22, 2026: their weeks 14-15 are a backtest, '
              'not numbers saved before kickoff, and their live test starts with the first games saved after that.</p>'
              f'{_shadow_table(rows, season)}</details>')
    foot = f'<p class="fine">{html.escape(stamp)} Final scores from nflverse. Paper bets only.</p>' if stamp else ""
    return f'{RACE_START}<section class="race">{intro}{panels}{base}{games}{tuesday}{shadow}{foot}</section>{RACE_END}'


def race_for(picks_dir: str, shadow_dir: str, stamp: str, scores: pd.DataFrame | None = None) -> str:
    if scores is None:
        from nfl_market.data.games import download_games

        scores = pd.read_csv(download_games(refresh=False))
    return race_html(load_rows(picks_dir, shadow_dir, scores) if Path(shadow_dir).is_dir() else [], stamp, season_record(shadow_dir, scores),
                     tuesday_section(picks_dir, scores))


def tuesday_section(picks_dir: str | Path, scores: pd.DataFrame) -> str:
    """The Tuesday tracker's part of the tab, or "" when it cannot be built."""
    try:
        import tuesday_track

        return tuesday_track.section(Path(picks_dir) / "tuesday", scores)
    except Exception as exc:  # noqa: BLE001  never block the tab
        print(f"Tuesday tracker skipped: {exc!r}")
        return ""


def season_record(shadow_dir: str | Path, scores: pd.DataFrame):
    """(scorecard with 2026 weeks 1..N, N) from scorecard_live, or None when it cannot be built (the table then falls back to the two-part layout)."""
    try:
        import scorecard_live

        return scorecard_live.live_scorecard(shadow_dir, scores)
    except Exception as exc:  # noqa: BLE001  never block the tab
        print(f"season record skipped: {exc!r}")
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--picks-dir", default="/mnt/project-files/market-hawk/picks")
    ap.add_argument("--shadow-dir", default=SHADOW_DIR)
    a = ap.parse_args(argv)
    from nfl_market.data.games import download_games

    rows = load_rows(a.picks_dir, a.shadow_dir, pd.read_csv(download_games(refresh=True)))
    print(f"{len(rows)} tracked games, {sum(r['final'] for r in rows)} final")
    for m in ORDER:
        if any(m in r["preds"] for r in rows):
            t, s = record(rows, m, "total"), record(rows, m, "spread")
            f = lambda x: f"{x['w']}-{x['l']}-{x['p']} {x['units']:+.2f}u" if x["n"] else "-"  # noqa: E731
            print(f"{m:14s} totals {f(t):22s} spreads {f(s)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
