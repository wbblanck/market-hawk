"""Build the private paper-picks page (HTML) from a priced scratch DuckDB, with a plain-language
"why" dropdown under every game.

    python scripts/build_picks_page.py --db /tmp/picks.duckdb --out picks.html [--json picks.json]

Run after ``load_espn_odds.py`` and ``price_slate.py --record-bets`` on the same ``--db``. For every game the
dropdown refits the models that priced it (as of now, same rule as ``price_slate``: ridge_v3 for the spread, the average of
xgb_v3 and TabPFN for the over/under), splits the margin and total prediction into drivers (``nfl_market.models.explain``; contributions add up to the prediction) and compares model with
market. Paper only; the page says so and says what the model cannot see. Stadium forecasts come from the
``weather_forecasts.csv`` that ``price_slate.py`` writes next to the db.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import duckdb
import numpy as np
import pandas as pd

import matchup_context
import picks_results
import picks_theme
import scorecard_live
import shadow_results
from picks_theme import PAGE_CSS
from nfl_market.data.games import download_games, load_games
from nfl_market.markets import best_price, teasers, watch_list
from nfl_market.models.explain import contributions, raw_facts, top_drivers

ET = ZoneInfo("America/New_York")


def dec(a: float) -> float:
    return 1 + a / 100 if a > 0 else 1 + 100 / -a


def odds(o) -> str:
    o = int(o)
    return f"+{o}" if o > 0 else str(o)


def pts(x: float) -> str:
    return f"{abs(x):.1f}"


def fair_line(sub: pd.DataFrame) -> float | None:
    """Line where the 'no push' win probability crosses 50% (linear interpolation on the priced ladder)."""
    sub = sub.sort_values("line").drop_duplicates("line")
    x, y = sub["line"].to_numpy(), sub["p_win_no_push"].to_numpy()
    for i in range(len(x) - 1):
        if (y[i] - .5) * (y[i + 1] - .5) <= 0 and y[i] != y[i + 1]:
            return float(x[i] + (.5 - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i]))
    return None


def spread_text(home: str, away: str, line: float) -> str:
    if line < 0:
        return f"{home} -{abs(round(line, 1)):g}"
    if line > 0:
        return f"{away} -{abs(round(line, 1)):g}"
    return "PK"


def pick_text(market: str, sel: str, line, g: dict) -> str:
    if market == "total":
        return f"{sel.capitalize()} {line:g}"
    team = g["home"] if sel == "home" else g["away"]
    return f"{team} ML" if market == "moneyline" else f"{team} {line:+g}"


def collect(db: str) -> list[dict]:
    con = duckdb.connect(db, read_only=True)
    fp = con.execute("select * from fair_prices").df()
    q = con.execute("select * from quote_snapshots").df()
    pb = con.execute("select * from paper_bets").df()
    sched = load_games().set_index("game_id")
    out = []
    for gid, gq in q.groupby("event_id"):
        f = fp[fp.game_id == gid]
        ms = gq[(gq.market == "spread") & (gq.selection == "home")].iloc[0]
        mt = gq[(gq.market == "total") & (gq.selection == "over")].iloc[0]
        row = sched.loc[gid]
        g = dict(
            id=gid, away=row.away_team, home=row.home_team, kick=pd.Timestamp(gq.kickoff_utc.iloc[0]).tz_localize("UTC").isoformat(),
            fair_home_spread=fair_line(f[(f.market == "spread") & (f.selection == "home")]),
            mkt_home_spread=float(ms.line), mkt_spread_odds=int(ms.odds_american),
            fair_total=fair_line(f[(f.market == "total") & (f.selection == "over")]),
            mkt_total=float(mt.line), p_home=float(f[(f.market == "moneyline") & (f.selection == "home")].p_win_no_push.iloc[0]),
        )
        tm = f[f.market == "total"].sort_values("written_at_utc")
        g["total_model"] = str(tm.model_id.iloc[-1]) if len(tm) else None
        cand = []
        for _, r in gq.iterrows():
            m = f[(f.market == r.market) & (f.selection == r.selection)]
            if r.market != "moneyline":
                m = m[np.isclose(m.line, r.line)]
            if m.empty:
                continue
            m = m.iloc[0]
            cand.append(dict(market=r.market, sel=r.selection, line=None if pd.isna(r.line) else float(r.line),
                             odds=int(r.odds_american), p=float(m.p_win),
                             ev=float(m.p_win * (dec(int(r.odds_american)) - 1) - m.p_loss)))
        g["cand"] = cand
        g["bets"] = [dict(market=b.market, sel=b.selection, line=None if pd.isna(b.line) else float(b.line),
                          odds=int(b.odds_american), p=float(b.p_win), ev=float(b.ev_per_unit), stake=float(b.stake_units))
                     for b in pb[pb.game_id == gid].itertuples()]
        out.append(g)
    return sorted(out, key=lambda g: g["kick"])


def explain_all(games_out: list[dict], as_of: pd.Timestamp, forecasts: pd.DataFrame | None = None) -> dict[str, dict]:
    """Refit the models that priced the slate as of now and return drivers + raw facts per game id."""
    import price_slate as ps

    sched = load_games()
    ids = [g["id"] for g in games_out]
    test = sched[sched.game_id.isin(ids)].copy()
    test["home_score"] = np.nan
    test["away_score"] = np.nan
    test["label_available_at_utc"] = pd.NaT
    test = test.reset_index(drop=True)
    train = sched[sched["label_available_at_utc"].notna() & (sched["label_available_at_utc"] < as_of)]
    # TabPFN gives no reasons, so the average is explained by xgb_v3's drivers plus one line for where TabPFN moved it
    total_of = {g["id"]: g.get("total_model") or ps.DEFAULT_MODEL for g in games_out}
    averaged = {k for k, mid in total_of.items() if mid == ps.DEFAULT_TOTAL_MODEL}
    total_of.update({k: ps.TOTAL_PARTS[0] for k in averaged})
    tab = {g["id"]: g.get("raw_tabpfn_total") for g in games_out}
    fitted = {}
    for mid in {ps.DEFAULT_MODEL, *total_of.values()}:
        model = ps.make_model(mid)
        if forecasts is not None and hasattr(model, "set_forecasts"):
            model.set_forecasts(forecasts)
        fitted[mid] = model.fit(train.reset_index(drop=True))
    model = fitted[ps.DEFAULT_MODEL]
    drivers = {mid: contributions(m, test) for mid, m in fitted.items()}
    R = raw_facts(model, test)
    res = {}
    for i, gid in enumerate(test.game_id):
        res[gid] = dict(
            margin=drivers[ps.DEFAULT_MODEL]["margin"].iloc[i].to_dict(), total=drivers[total_of[gid]]["total"].iloc[i].to_dict(),
            facts={k: (None if pd.isna(v) else float(v)) for k, v in R.iloc[i].items()},
            sd_margin=float(model.inner_["margin"][1]), sd_total=float(fitted[total_of[gid]].inner_["total"][1]))
        if gid in averaged and tab[gid] is not None:
            t, f = res[gid]["total"], res[gid]["facts"]
            f["xgb_total"], f["tabpfn_total"] = t["prediction"], tab[gid]
            t[TABPFN_DRIVER] = (tab[gid] - t["prediction"]) / 2.0
            t["prediction"] += t[TABPFN_DRIVER]
    return res


#: driver name for the second half of the over/under average
TABPFN_DRIVER = "Second model (TabPFN)"


def _fact_line(group: str, g: dict, f: dict) -> str:
    h, a = g["home"], g["away"]
    v = lambda k: f.get(k)
    try:
        if group.startswith("Play-by-play"):
            return (f"Offence EPA per play over the last 8 games: {h} {v('home_off_epa_l8'):+.2f}, {a} {v('away_off_epa_l8'):+.2f}. "
                    f"Defence (lower is better): {h} {v('home_def_epa_l8'):+.2f}, {a} {v('away_def_epa_l8'):+.2f}.")
        if group == TABPFN_DRIVER:
            return (f"XGBoost says {v('xgb_total'):.1f} total points and TabPFN says {v('tabpfn_total'):.1f}. The model's number is their average. "
                    "TabPFN does not give reasons, so the other bars are XGBoost's.")
        if group.startswith("Quarterback"):
            out = [t for t, k in ((h, "home_qb_out"), (a, "away_qb_out")) if v(k) == 1.0]
            status = (f"{' and '.join(out)}'s expected starter is listed Out or Doubtful." if out
                      else "Neither expected starter is listed Out or Doubtful.")
            return f"{status} Recent EPA per dropback: {h} {v('home_qb_epa'):+.2f}, {a} {v('away_qb_epa'):+.2f}."
        if group.startswith("Team strength"):
            return f"Elo ratings: {h} {v('home_elo'):.0f}, {a} {v('away_elo'):.0f}."
        if group.startswith("Recent scoring"):
            return (f"Last 8 games, points scored / allowed: {h} {v('home_pf_l8'):.1f} / {v('home_pa_l8'):.1f}, "
                    f"{a} {v('away_pf_l8'):.1f} / {v('away_pa_l8'):.1f}.")
        if group.startswith("Weather"):
            if v("wx_outdoor") != 1.0:
                return "Indoor or retractable-roof stadium, so no wind, cold or rain. The bar is the effect of playing indoors."
            if v("wx_wind") is None:
                return "Outdoor game, but no forecast was available, so the model used an average."
            rain = "rain or snow expected" if v("wx_precip") == 1.0 else "no rain or snow expected"
            temp = f"{40 - v('wx_cold'):.0f}°F" if v("wx_cold") else "40°F or warmer"
            return f"Forecast at kickoff: wind {v('wx_wind'):.0f} mph, {temp}, {rain}."
        if group.startswith("Rest"):
            return f"Days of rest: {h} {v('home_rest'):.0f}, {a} {v('away_rest'):.0f}. Home field is built into this group."
    except (TypeError, ValueError):
        return ""
    return ""


def why_html(g: dict, ex: dict, ctx=None) -> str:
    h, a = g["home"], g["away"]
    m, t, f = ex["margin"], ex["total"], ex["facts"]
    pm, pt = m["prediction"], t["prediction"]
    favored = h if pm >= 0 else a
    parts = []
    # Spread
    mk = spread_text(h, a, g["mkt_home_spread"])
    fs = spread_text(h, a, g["fair_home_spread"]) if g["fair_home_spread"] is not None else "n/a"
    gap_s = (g["mkt_home_spread"] - g["fair_home_spread"]) if g["fair_home_spread"] is not None else 0.0
    side = h if gap_s > 0 else a  # market home line higher than fair means the market likes home less
    parts.append(f"<h4>Who wins and by how much</h4><p>The model expects {favored} to win by about {pts(pm)} points on average. "
                 f"Its fair spread is {fs}; the market has {mk}. "
                 + (f"That is a {pts(gap_s)}-point gap, with the model liking {side} more than the market does." if abs(gap_s) >= 0.5
                    else "The two are within half a point.") + "</p>")
    top3 = {n for n, _ in top_drivers(pd.Series(m), 3)}
    rows_m = sorted(((n, v, _fact_line(n, g, f) if n in top3 else "") for n, v in m.items() if n not in ("intercept", "prediction")), key=lambda r: -abs(r[1]))
    base = m["intercept"]
    parts.append(picks_theme.driver_bars(rows_m, a, h) +
                 f"<p class=\"fine\">Bars are points of margin. Starting point: the average game in the training data is won by the home team by {base:.1f} points. "
                 "Detail is shown for the three biggest drivers. The fair spread differs a little from the average margin because final margins bunch up on numbers like 3 and 7.</p>")
    # Total
    gap_t = g["fair_total"] - g["mkt_total"] if g["fair_total"] is not None else 0.0
    parts.append(f"<h4>How many points</h4><p>The model expects {pt:.1f} total points; the market has {g['mkt_total']:g}. "
                 + (f"The model is {pts(gap_t)} points {'higher' if gap_t > 0 else 'lower'}." if abs(gap_t) >= 0.5 else "They are within half a point.") + "</p>")
    top3 = {n for n, _ in top_drivers(pd.Series(t), 3)}
    rows_t = sorted(((n, v, _fact_line(n, g, f) if n in top3 or n == TABPFN_DRIVER else "") for n, v in t.items() if n not in ("intercept", "prediction")), key=lambda r: -abs(r[1]))
    parts.append(picks_theme.driver_bars(rows_t, "fewer points", "more points") +
                 f"<p class=\"fine\">Starting point: the average game in the training data has {t['intercept']:.1f} total points.</p>")
    # Bets
    if g["bets"] or g.get("wx_under"):
        bl = "".join(f"<li><b>{html.escape(pick_text(b['market'], b['sel'], b['line'], g))} {odds(b['odds'])}</b>: the model gives it {b['p']*100:.0f}% to win. "
                     f"At that price you need {100/dec(b['odds']):.0f}% to break even, so the paper edge is {b['ev']*100:+.0f}% per unit staked.</li>" for b in g["bets"])
        wu = g.get("wx_under")
        if wu:
            bl += (f"<li><b>Under {wu['line']:g} {odds(wu['odds'])}</b>: this one comes from the bad-weather rule, not the model. The forecast has 15+ mph wind, rain or snow, "
                   f"and unders on games like this went {picks_results.WEATHER_BACKTEST} from 2018 to 2024. At this price you need {100/dec(wu['odds']):.0f}% to break even.</li>")
        parts.append(f"<h4>Why a paper bet</h4><ul>{bl}</ul>")
    big = abs(gap_s) >= 3 or abs(gap_t) >= 3
    parts.append("<p class=\"fine\">" + ("A gap this big usually means the market knows something the model does not, such as an injury that is not a quarterback, "
                 "or a late lineup change. " if big else "") +
                 "The model sees the stadium weather forecast, but not injuries beyond the listed starting quarterback or anything from the 2025 season (held out on purpose). "
                 "It has not beaten the closing line in any backtest.</p>")
    if ctx is not None:
        parts.append(ctx.for_game(g["away"], g["home"], pd.Timestamp(g["kick"])))
    return "".join(parts)


JS = """
(function(){
var cards=[].slice.call(document.querySelectorAll('.card[data-kick]'));
var chips=[].slice.call(document.querySelectorAll('.chip[data-day]'));
chips.forEach(function(c){c.addEventListener('click',function(){
  chips.forEach(function(x){x.setAttribute('aria-pressed',x===c?'true':'false')});
  cards.forEach(function(k){k.hidden=!(c.dataset.day==='all'||k.dataset.day===c.dataset.day)});
});});
var cd=document.getElementById('cd'),who=document.getElementById('nextwho');
function fmt(ms){var s=Math.max(0,Math.floor(ms/1000)),d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);
  return (d?d+'d ':'')+(h||d?h+'h ':'')+m+'m';}
function tick(){
  var now=Date.now(),next=null;
  cards.forEach(function(k){var t=Date.parse(k.dataset.kick);if(t>now&&(!next||t<Date.parse(next.dataset.kick)))next=k;});
  if(!next){who.textContent='No upcoming games on this page';cd.textContent='';return;}
  who.textContent=next.dataset.name;cd.textContent=' in '+fmt(Date.parse(next.dataset.kick)-now);
}
if(cd&&who){tick();setInterval(tick,30000);}
})();
"""


def total_source(games_out: list[dict]) -> str:
    """Which model the over/unders on this page came from, in words."""
    ids = {g.get("total_model") for g in games_out} - {None}
    if ids == {"xgb_v3"}:
        return "xgb_v3 alone, because TabPFN could not run on this refresh"
    if ids == {"ridge_v3"}:
        return "ridge_v3"
    return "the average of xgb_v3 and TabPFN"


def heat_table(games_out: list[dict]) -> str:
    """Slate at a glance: one row per game, cells shaded by how big the model-market gap or edge is (rank beneath, 1 = biggest)."""
    rows = []
    for g in games_out:
        gs = None if g["fair_home_spread"] is None else g["mkt_home_spread"] - g["fair_home_spread"]  # + means the model likes home more
        gt = None if g["fair_total"] is None else g["fair_total"] - g["mkt_total"]
        bets = [b["ev"] for b in g["bets"]]
        rows.append((g, gs, gt, max(bets) if bets else None))

    def ranks(vals):
        order = sorted((i for i, v in enumerate(vals) if v is not None), key=lambda i: -abs(vals[i]))
        return {i: r + 1 for r, i in enumerate(order)}

    rs, rt, re_ = ranks([r[1] for r in rows]), ranks([r[2] for r in rows]), ranks([r[3] for r in rows])
    mx = [max([abs(r[k]) for r in rows if r[k] is not None] or [1.0]) for k in (1, 2, 3)]

    def cell(val, rank, k, text):
        if val is None:
            return '<td class="n">&ndash;</td>'
        pct = 10 + 55 * abs(val) / mx[k - 1]
        return f'<td class="h" style="--hc:color-mix(in srgb,var(--model) {pct:.0f}%,transparent)"><b>{html.escape(text)}</b><i>#{rank}</i></td>'

    body = []
    for i, (g, gs, gt, ev) in enumerate(rows):
        ko = pd.Timestamp(g["kick"]).astimezone(ET)
        s_txt = None if gs is None else f'{g["home"] if gs > 0 else g["away"]} {abs(gs):.1f}'
        t_txt = None if gt is None else f'{"Over" if gt > 0 else "Under"} {abs(gt):.1f}'
        e_txt = None if ev is None else f"{ev*100:+.0f}%"
        body.append(f'<tr><td><a href="#g-{g["id"]}"><span class="lgp">{picks_theme.logo(g["away"], "lg lgs")}{picks_theme.logo(g["home"], "lg lgs")}</span>{g["away"]} @ {g["home"]}</a><span class="t">{ko.strftime("%a %-I:%M %p")}</span></td>'
                    + cell(gs, rs.get(i), 1, s_txt) + cell(gt, rt.get(i), 2, t_txt)
                    + ('<td class="n">weather under</td>' if ev is None and g.get("wx_under") else cell(ev, re_.get(i), 3, e_txt)) + "</tr>")
    return ('<div class="heat-wrap"><table class="heat"><caption class="fine" style="text-align:left;caption-side:top;margin-bottom:4px">'
            'Slate at a glance. Darker means a bigger gap between model and market. The small number is the rank among these games, 1 is biggest. '
            'Spread shows which team the model likes more than the market does.</caption>'
            '<thead><tr><th>Game</th><th>Spread gap</th><th>Total gap</th><th>Paper edge</th></tr></thead><tbody>' + "".join(body) + "</tbody></table></div>")


def add_weather_unders(games_out: list[dict], forecasts: pd.DataFrame | None, now: pd.Timestamp) -> int:
    """A 1-unit paper under on each game the bad-weather rule flags, a regular paper pick since 2026-12-24 (Will).

    Stored as ``wx_under`` rather than in ``bets`` because it has no model probability or edge; ``picks_results.grade`` puts it in
    the main record. It is the game's one total bet, so a model total bet on a flagged game is dropped here (price_slate already
    does that; this covers a forecast that turned bad after pricing). Backtest 2018-2024: 141-92-2
    (docs/results/experiments/weather_under_rule.md). Not recorded inside 15 minutes of kickoff.
    """
    if forecasts is None or forecasts.empty or "bad_weather" not in forecasts:
        return 0
    bad = set(forecasts.loc[forecasts["bad_weather"].astype(bool), "game_id"])
    n = 0
    for g in games_out:
        if g["id"] not in bad or now >= pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15) or g.get("wx_under"):
            continue
        u = [c for c in g.get("cand", []) if c["market"] == "total" and c["sel"] == "under"
             and c["line"] is not None and np.isclose(c["line"], g["mkt_total"])]
        if u:
            g["wx_under"] = dict(market="total", sel="under", line=g["mkt_total"], odds=u[0]["odds"], stake=1.0)
            g["bets"] = [b for b in g["bets"] if b["market"] != "total"]
            n += 1
    return n


EARLY_TOTAL_EDGE = 1.0


def add_model_numbers(games_out: list[dict], mp: pd.DataFrame | None) -> None:
    """Attach the raw (un-anchored) model numbers from price_slate's ``model_predictions.csv``."""
    if mp is None or mp.empty:
        return
    m = mp.drop_duplicates("game_id", keep="last").set_index("game_id")
    for g in games_out:
        if g["id"] not in m.index:
            continue
        r = m.loc[g["id"]]
        for k, c in (("raw_total", "raw_pred_total"), ("raw_home_margin", "raw_pred_margin"),
                     ("w_total", "w_total"), ("w_margin", "w_margin"),
                     ("raw_blend_total", "raw_total_blend"), ("raw_xgb_total", "raw_total_xgb_v3"),
                     ("raw_ridge_total", "raw_total_ridge_v3"), ("raw_tabpfn_total", "raw_total_tabpfn_v2")):
            if c in r and pd.notna(r[c]):
                g[k] = float(r[c])


def add_early_totals(games_out: list[dict], now: pd.Timestamp) -> int:
    """Early-totals forward test (Will, 2026-11-29): a 1-unit paper total on the raw model's side when it differs
    from the market total by >= 1 point. Results keep the *earliest* such pick per game and score it by closing-line
    value (did the total move our way by kickoff) as well as win/loss. Kept apart from the model's bets
    (``early_total``, its own record in Results). Backtest lead: docs/results/experiments/anchor_totals_findings.md.
    """
    n = 0
    for g in games_out:
        if g.get("early_total") or g.get("raw_total") is None or now >= pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15):
            continue
        edge = g["raw_total"] - g["mkt_total"]
        if abs(edge) < EARLY_TOTAL_EDGE:
            continue
        sel = "over" if edge > 0 else "under"
        c = [c for c in g.get("cand", []) if c["market"] == "total" and c["sel"] == sel
             and c["line"] is not None and np.isclose(c["line"], g["mkt_total"])]
        if c:
            g["early_total"] = dict(market="total", sel=sel, line=g["mkt_total"], odds=c[0]["odds"], stake=1.0,
                                    raw_total=round(g["raw_total"], 2), at=now.isoformat())
            n += 1
    return n


BLEND_EDGE = 1.0


def add_blend_tracker(games_out: list[dict], now: pd.Timestamp) -> int:
    """Separate forward test (Will, 2026-12-10): the equal-weight ridge_v3 + xgb_v3 blend as a totals model.

    Per game this stores the raw (un-anchored) ridge_v3 and blend totals next to the market total, so the Results
    section can compare average miss on every game, plus a 1-unit paper total on the blend's side when it differs
    from the market total by >= 1 point and the same rule for ridge_v3 as the control. Neither is part of the
    model's record. Plan: docs/methodology/preregistration_blend_totals_forward.md.
    """
    n = 0
    for g in games_out:
        ridge = g.get("raw_ridge_total", g.get("raw_total"))   # raw_total was ridge_v3's number until the over/under switch
        if g.get("blend_total") or g.get("raw_blend_total") is None or ridge is None \
                or now >= pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15):
            continue
        rec = dict(line=g["mkt_total"], raw_ridge=round(ridge, 2), raw_blend=round(g["raw_blend_total"], 2),
                   at=now.isoformat())
        for key, raw in (("blend_bet", g["raw_blend_total"]), ("ridge_bet", ridge)):
            edge = raw - g["mkt_total"]
            rec[key] = None
            if abs(edge) < BLEND_EDGE:
                continue
            sel = "over" if edge > 0 else "under"
            c = [c for c in g.get("cand", []) if c["market"] == "total" and c["sel"] == sel
                 and c["line"] is not None and np.isclose(c["line"], g["mkt_total"])]
            if c:
                rec[key] = dict(market="total", sel=sel, line=g["mkt_total"], odds=c[0]["odds"], stake=1.0)
        g["blend_total"] = rec
        n += 1
    return n


def add_watch_list(games_out: list[dict], now: pd.Timestamp) -> int:
    """Note picks that fall into a segment-search watch-list segment (Will, 2026-11-29).

    Kept apart from the model's bets (``watch``, its own record in Results); see ``nfl_market.markets.watch_list``.
    Not recorded inside 15 minutes of kickoff. Returns the number of notes added.
    """
    sched = load_games().set_index("game_id")
    n = 0
    for g in games_out:
        if "watch" in g or now >= pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15):
            continue
        hr = sched.at[g["id"], "home_rest"] if g["id"] in sched.index else None
        ar = sched.at[g["id"], "away_rest"] if g["id"] in sched.index else None
        g["watch"] = watch_list.watch_picks(g, hr, ar)
        n += len(g["watch"])
    return n


def add_teaser_legs(games_out: list[dict], now: pd.Timestamp) -> int:
    """Separate paper tracker (Will, 2026-12-22): six-point teaser legs through 3 and 7 (``nfl_market.markets.teasers``).

    Kept apart from the model's bets (``teaser_leg``, its own record in Results). Not recorded inside 15 minutes of kickoff.
    """
    n = 0
    for g in games_out:
        if g.get("teaser_leg") or now >= pd.Timestamp(g["kick"]) - pd.Timedelta(minutes=15):
            continue
        leg = teasers.teaser_leg(g.get("mkt_home_spread"))
        if leg:
            g["teaser_leg"] = leg
            n += 1
    return n


def load_best_prices(prices_path: str | None, ladder_path: Path, now: pd.Timestamp) -> dict | None:
    """Prices from fetch_page_prices.py plus the market-centred ladder from price_slate.py; None when unusable or old."""
    if not prices_path or not Path(prices_path).exists() or not ladder_path.exists():
        return None
    d = json.loads(Path(prices_path).read_text())
    at = pd.Timestamp(d["checked_at"])
    if not d["quotes"] or now - at > best_price.MAX_AGE:
        print(f"best prices skipped: {len(d['quotes'])} prices, checked {at}")
        return None
    return dict(quotes=d["quotes"], missing=d["missing"], at=at, ladder=pd.read_csv(ladder_path))


def best_html(best: dict | None, g: dict, b: dict) -> str:
    """The "Best price" line under one pick (display only: never saved to the slate JSON or graded)."""
    if best is None:
        return ""
    o = best_price.best_offer(best["quotes"], best["ladder"], g["id"], b["market"], b["sel"], b["line"], b["odds"])
    if o is None:
        return ""
    exch = o["venue"] in best_price.FEES
    size = "" if not exch else f", ${o['size']:,.0f} available" if o["size"] is not None else ", amount available not shown"
    cents = round(o["gain"] * 100, 1)
    vs = (f"about {cents:g} cents per $1 better than the price above" if cents >= 0.1
          else "worse than the price above, which may have moved" if cents <= -0.1 else "the price above is still the best" if o["venue"] == "draftkings" else "same value as the price above")
    if o["moved"]:
        vs = "the line has moved, so nobody still has the number above"
    return (f'<span class="best"><b>Best price: {html.escape(best_price.NAMES.get(o["venue"], o["venue"]))}</b> '
            f'{html.escape(pick_text(b["market"], b["sel"], o["line"], g))} at {odds(best_price.american(o["net"]))}'
            f'{" after fees" if exch else ""} <i>({vs}{size})</i></span>')


def best_note(best: dict | None) -> str:
    if best is None:
        return ""
    names = sorted({best_price.NAMES.get(q["venue"], q["venue"]) for q in best["quotes"]}, key=str.lower)
    miss = f" No prices came through from {html.escape(' or '.join(best['missing']))}." if best["missing"] else ""
    return (f'<p class="fine bestnote">Best prices checked {best["at"].astimezone(ET).strftime("%a %b %-d at %-I:%M %p ET")} at '
            f'{html.escape(", ".join(names))}.{miss} They move, and not every site is open in every state. '
            'The paper record still uses the DraftKings price.</p>')


def build(games_out: list[dict], explain: dict[str, dict], stamp: str, results: str = "", ctx=None, race: str = "",
          n_final: int = 0, scorecard: str | None = None, best: dict | None = None) -> str:
    now = pd.Timestamp.now(tz="UTC")
    sc_path = ROOT / "docs" / "results" / "step3_walkforward.md"
    all_path = ROOT / "docs" / "results" / "model_scorecard.csv"  # every tracked model, 2021-24 and 2026 wk 1-13 (Will, 2026-12-10)
    if scorecard is None:  # no shadow ledger: the saved weeks 1-13 numbers, still wrapped so the nightly run can update it later
        scorecard = (scorecard_live.SC_START + picks_theme.model_scorecard_html(all_path.read_text()) + scorecard_live.SC_END if all_path.exists()
                     else picks_theme.scorecard_html(sc_path.read_text()) if sc_path.exists() else "")
    cards, days = [], []
    for g in games_out:
        kick = pd.Timestamp(g["kick"])
        ko = kick.astimezone(ET)
        day, tm = ko.strftime("%a %b %-d"), ko.strftime("%-I:%M %p ET")
        if day not in days:
            days.append(day)
        mkt_m = -g["mkt_home_spread"]
        mdl_m = None if g["fair_home_spread"] is None else -g["fair_home_spread"]
        gap_s = mdl_m is not None and abs(mdl_m - mkt_m) >= 3
        lean = None if mdl_m is None or abs(mdl_m - mkt_m) < 0.5 else ("home" if mdl_m > mkt_m else "away")
        gap_t = g["fair_total"] is not None and abs(g["fair_total"] - g["mkt_total"]) >= 3
        started = now >= kick - pd.Timedelta(minutes=15)
        bets = "".join(
            f'<div class="bet"><span class="pick">{html.escape(pick_text(b["market"], b["sel"], b["line"], g))}</span> '
            f'<span class="odds">{odds(b["odds"])}</span>'
            f'<span class="meta">Model {b["p"]*100:.1f}% to win · paper edge {b["ev"]*100:+.1f}% · 1 unit</span>'
            f'{"" if started else best_html(best, g, b)}</div>' for b in g["bets"])
        wu = g.get("wx_under")
        wxu = (f'<div class="bet"><span class="pick">Under {wu["line"]:g}</span> <span class="odds">{odds(wu["odds"])}</span>'
               '<span class="meta">Weather under: bad-weather forecast, picked by the weather rule rather than the model · 1 unit</span>'
               f'{"" if started else best_html(best, g, dict(wu, market="total", sel="under"))}</div>'
               if wu else "")
        et = g.get("early_total")
        if et:
            wxu += (f'<div class="bet"><span class="pick">{et["sel"].capitalize()} {et["line"]:g}</span> '
                    f'<span class="odds">{odds(et["odds"])}</span><span class="meta">Early total: model alone says '
                    f'{et["raw_total"]:.1f}; scored on whether the line moves our way by kickoff, tracked separately · 1 unit</span></div>')
        tz = g.get("teaser_leg")
        if tz:
            wxu += (f'<div class="bet info"><span class="pick">{html.escape(pick_text("spread", tz["sel"], tz["teased"], g))}</span> '
                    f'<span class="meta">Teaser leg: {html.escape(pick_text("spread", tz["sel"], tz["line"], g))} moved 6 points. '
                    'Paper only, tracked separately from the model</span></div>')
        ml = [c for c in g.get("cand", []) if c["market"] == "moneyline" and c["ev"] >= 0.02]
        if ml and not any(b["market"] == "moneyline" for b in g["bets"]):
            c = max(ml, key=lambda z: z["ev"])
            wxu += (f'<div class="bet info"><span class="pick">{html.escape(pick_text(c["market"], c["sel"], c["line"], g))}</span> '
                    f'<span class="odds">{odds(c["odds"])}</span><span class="meta">Moneyline value, info only (not a paper bet): '
                    f'model {c["p"]*100:.1f}% to win · edge {c["ev"]*100:+.1f}%</span></div>')
        wl = "".join(
            f'<div class="bet"><span class="pick">{html.escape(pick_text(w["market"], w["sel"], w["line"], g))}</span> '
            f'<span class="odds">{odds(w["odds"])}</span><span class="meta">Watch list: '
            f'{html.escape(watch_list.label(w))}. Unproven pattern from the backtest, tracked separately · 1 unit</span>'
            f'{"" if started or any((b["market"], b["sel"], b["line"]) == (w["market"], w["sel"], w["line"]) for b in g["bets"]) else best_html(best, g, w)}</div>'
            for w in g.get("watch") or [])
        if not bets and wu:
            pass  # the weather under is this game's paper bet
        elif not bets and started:
            top = sorted(g["cand"], key=lambda z: -z["ev"])[:2]
            lean = "; ".join(f'{pick_text(c["market"], c["sel"], c["line"], g)} {odds(c["odds"])} (edge {c["ev"]*100:+.0f}%)' for c in top)
            bets = f'<span class="none">Inside the 15-minute pre-kickoff window, so no paper bet can be recorded. Model leaned {html.escape(lean)}.</span>'
        elif not bets:
            bets = '<span class="none">No paper bet (edge under 2%).</span>'
        why = ""
        if g["id"] in explain:
            why = f'<details class="why"><summary>Why the model says this</summary><div class="body">{why_html(g, explain[g["id"]], ctx)}</div></details>'
        fs = spread_text(g["home"], g["away"], g["fair_home_spread"]) if g["fair_home_spread"] is not None else "n/a"
        tags = (' <span class="tag gapbig">Big gap</span>' if gap_s or gap_t else "")
        if g.get("watch"):
            tags += ' <span class="tag gapbig">Watch list</span>'
        if now < kick - pd.Timedelta(minutes=15):
            st, st_cls = "Open", "open"
        elif now < kick:
            st, st_cls = "Locked", "locked"
        elif now < kick + pd.Timedelta(hours=3.5):
            st, st_cls = "Locked", "locked"
        else:
            st, st_cls = "Awaiting final", "wait"
        tags += f' <span class="tag st {st_cls}" data-st="{g["id"]}">{st}</span>'
        spread_vals = (f'<span><i class="k d"></i>Model <b>{html.escape(fs)}</b></span>'
                       f'<span><i class="k m"></i>Market <b>{html.escape(spread_text(g["home"], g["away"], g["mkt_home_spread"]))}</b> {odds(g["mkt_spread_odds"])}</span>')
        total_vals = (f'<span><i class="k d"></i>Model <b>{g["fair_total"]:.1f}</b></span>'
                      f'<span><i class="k m"></i>Market <b>{g["mkt_total"]:g}</b></span>')
        if g.get("raw_total") is not None:
            total_vals += f'<span class="fine">Model alone {g["raw_total"]:.1f}</span>'
        if g.get("raw_home_margin") is not None:
            spread_vals += (f'<span class="fine">Model alone '
                            f'{html.escape(spread_text(g["home"], g["away"], -g["raw_home_margin"]))}</span>')
        cards.append(
            f'<article class="card" id="g-{g["id"]}" data-kick="{kick.isoformat()}" data-day="{day}" data-name="{g["away"]} at {g["home"]}">'
            f'{picks_theme.matchup(g["away"], g["home"], lean)}'
            f'<div class="ch"><span class="m">{g["away"]} @ {g["home"]}{tags}</span><span class="t">{day} · {tm}</span></div>'
            f'<span class="final" data-game="{g["id"]}"></span>'
            f'<div class="mk"><div class="name">Spread</div>{picks_theme.strip("spread", mdl_m, mkt_m, None, g["away"], g["home"])}<div class="vals">{spread_vals}</div></div>'
            f'<div class="mk"><div class="name">Total points</div>{picks_theme.strip("total", g["fair_total"], g["mkt_total"])}<div class="vals">{total_vals}</div></div>'
            f'<div class="bets">{bets}{wxu}{wl}</div>{why}</article>')
    chips = '<button class="chip" type="button" data-day="all" aria-pressed="true">All games</button>' + "".join(
        f'<button class="chip" type="button" data-day="{d}" aria-pressed="false">{d}</button>' for d in days)
    heat = heat_table(games_out)
    total_txt = total_source(games_out)
    nxt = next((g for g in games_out if pd.Timestamp(g["kick"]) > now), None)
    nxt_txt = f'{nxt["away"]} at {nxt["home"]}' if nxt else "No upcoming games on this page"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="claude:viewport-fit-sides" content="cover">
<title>Market Hawk</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap">
<style>{PAGE_CSS}{shadow_results.RACE_CSS}</style></head><body>{picks_theme.logo_defs()}<div class="wrap">
<header><p class="kicker">NFL paper picks</p><h1>Market Hawk</h1>
<p class="sub">Where the model and the market disagree, game by game. Each strip below is one number line: the market is the teal bar, the model is the orange dot, and after the game the result lands as a dark diamond.</p>
<p class="stamp">{html.escape(stamp)} Spreads from ridge_v3, over/unders from {total_txt} (with stadium weather forecasts), against DraftKings prices via ESPN. Paper bets are quarter-Kelly, capped at 1 unit on a 100-unit bankroll.</p>
{picks_results.fresh_html(now, now, n_final)}</header>
<nav class="tabs" role="tablist" aria-label="Page sections"><button type="button" role="tab" data-tab="picks" aria-selected="true">Picks</button>\
<button type="button" role="tab" data-tab="race" aria-selected="false">Model race</button></nav>
<div class="tabpane" id="tab-picks">
<div class="warn"><b>Treat these as a test of the plumbing, not as betting advice.</b>
<p>In the 2015 to 2024 backtest the model is a little better than the old one but still not better than the closing line. It now sees the stadium weather forecast, which made its totals more accurate in the backtest but did not beat the line. It sees nothing from the 2025 season (held out on purpose), and the injury data is whatever nflverse had at pricing time. On outdoor games forecast for 15+ mph wind or rain, the paper bet on the total is the under, whatever the model says.</p>
<p>Since Nov 29 the model's numbers are blended with the market before edges are worked out (the backtest showed its raw disagreement with the line is mostly noise): about 10% model near kickoff, up to about 30-45% six days out. "Model alone" shows the unblended number.</p></div>
<details class="how"><summary>How to read this page</summary>
<p><b>The strip.</b> Each game has one number line for the spread and one for the total. The teal bar is where the market (DraftKings) has the line. The orange dot is where the model thinks the line should be. The shaded stretch between them is the disagreement. After a game ends, a dark diamond shows what actually happened.</p>
<p><b>Spread side.</b> On the spread strip, right means the home team is favoured by more and left means the away team is. The thin tick in the middle is a pick'em game.</p>
<p><b>Paper bets.</b> When the model's edge over the price is at least 2%, the page records a pretend 1-unit bet. Games with a bad-weather forecast also get a pretend 1-unit bet on the under; that comes from a weather rule, not the model. Nothing is ever staked. "Units" is the profit or loss on those pretend bets: a win at +200 is +2.00 units, a loss is -1.00.</p>
<p><b>Best price.</b> Where the same side was cheapest when the page was built, across sportsbooks and exchanges, with the exchange's fee already taken off (fees checked {best_price.FEES_CHECKED}). Only the same line or a better number counts, and a better number is weighed against its price using how often games land on each margin. The pick, and the DraftKings price it is graded on, do not change.</p>
<p><b>Status.</b> Open means a paper bet could still be recorded. Locked means kickoff is within 15 minutes or has passed. Final means the score is in and the bet is settled in Results.</p>
<p><b>Big gap.</b> The model and market differ by 3 points or more. That usually means the market knows something the model cannot see, so treat it as a question, not an opportunity.</p>
<p><b>Watch list.</b> The game falls into a pattern that looked good in the 2015 to 2024 backtest (Monday night and primetime unders, the model's side when a team is off a bye, the away team when the total is 49 or more). None of them passed the statistical checks, so they are noted as separate 1-unit paper picks to see whether they hold up, not counted in the model's record.</p>
<p><b>What it cannot see.</b> Injuries other than the listed starting quarterback, and the 2025 season, which is held out on purpose. Weather comes from the stadium forecast at pricing time.</p></details>
{results}
<section aria-labelledby="up"><h2 id="up">Upcoming</h2>
<div class="nextbar"><span class="lab">Next kickoff</span><b id="nextwho">{html.escape(nxt_txt)}</b><span class="cd" id="cd"></span></div>
{best_note(best)}{heat}
<div class="chips" role="group" aria-label="Filter by day" style="margin:12px 0">{chips}</div>
<div class="legend" style="margin-bottom:10px"><span><i class="k d"></i>Model</span><span><i class="k m"></i>Market</span><span><i class="k a"></i>Result</span><span>Shaded stretch = the gap</span></div>
<div class="board">{''.join(cards)}</div></section>
{scorecard}
<ul class="notes">
<li>Spreads come from ridge_v3 and over/unders from {total_txt}. ridge_v3 and xgb_v3 train on 1999 to 2024 plus completed 2026 games, TabPFN on 2017 to 2024. Over/unders came from ridge_v3 through the Dec 23, 2026 refresh.</li>
<li>Paper bets allow one spread bet per game plus one total. In bad weather the total bet is always the under, counted in the record for games from Dec 24, 2026 on. Moneylines are shown as info only (from Nov 29; earlier moneyline bets stay on the record), because underdog moneylines took almost every side pick before.</li>
<li>Prices move. A quote older than 3 hours is too stale to stake by the model's own rules, and no bet can be recorded within 15 minutes of kickoff, so re-run before each kickoff.</li>
</ul></div>
<div class="tabpane" id="tab-race" hidden>{race}</div></div><script>{JS}</script><script>{shadow_results.TAB_JS}</script></body></html>"""


def _season(now: pd.Timestamp) -> int:
    return now.year if now.month >= 3 else now.year - 1


def results_for(picks_dir: str, stamp: str) -> tuple[str, int]:
    """The Results section and how many finished games it grades."""
    if not Path(picks_dir).is_dir():
        return picks_results.results_html([], stamp), 0
    from nfl_market.data.games import download_games

    scores = pd.read_csv(download_games(refresh=True))
    rows = picks_results.grade(picks_results.load_ledger(picks_dir), scores)
    return picks_results.results_html(rows, stamp), len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks-dir", default="/mnt/project-files/market-hawk/picks", help="folder of slate JSON files used to settle past picks")
    ap.add_argument("--shadow-dir", default=shadow_results.SHADOW_DIR, help="weekly shadow ledger written by shadow_track.py (Model race tab)")
    ap.add_argument("--json", default=None, help="also write the per-game data (spreads, totals, bets, drivers)")
    ap.add_argument("--prices", default=None, help="current prices from fetch_page_prices.py for the best-price lines")
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    games_out = collect(a.db)
    fc_path = Path(a.db).with_name("weather_forecasts.csv")
    forecasts = pd.read_csv(fc_path) if fc_path.exists() else None
    mp_path = Path(a.db).with_name("model_predictions.csv")
    add_model_numbers(games_out, pd.read_csv(mp_path) if mp_path.exists() else None)
    explain = explain_all(games_out, now, forecasts)
    # Early totals stopped 2026-11-30: the pre-registered Pinnacle test failed (docs/results/experiments/open_lines_2026.md)
    n_wx = add_weather_unders(games_out, forecasts, now)
    n_wl = add_watch_list(games_out, now)
    n_bl = add_blend_tracker(games_out, now)
    n_tz = add_teaser_legs(games_out, now)
    stamp = f"Updated {now.astimezone(ET).strftime('%a %b %-d at %-I:%M %p ET')}."
    if a.json:
        Path(a.json).write_text(json.dumps([dict(g, explain=explain.get(g["id"])) for g in games_out], indent=1, default=str))
    ctx = matchup_context.Context(matchup_context.load_pbp(_season(now)))
    picks_results.CTX = ctx
    results, n_final = results_for(a.picks_dir, stamp)
    try:
        race = shadow_results.race_for(a.picks_dir, a.shadow_dir, stamp)
    except Exception as exc:  # noqa: BLE001  the tracker tab must never block the picks page
        print(f"Model race tab skipped: {exc!r}")
        race = shadow_results.RACE_START + '<p class="fine">The Model race tab could not be built on this refresh.</p>' + shadow_results.RACE_END
    try:  # "How the models compare": weeks 1-13 plus every finished week since, from the saved pre-kickoff numbers
        scorecard = scorecard_live.scorecard_section(a.shadow_dir, pd.read_csv(download_games(refresh=False)))
    except Exception as exc:  # noqa: BLE001  never block the picks page
        print(f"Model scorecard update skipped (showing weeks 1-13): {exc!r}")
        scorecard = None
    best = load_best_prices(a.prices, Path(a.db).with_name("market_ladder.csv"), now)
    Path(a.out).write_text(build(games_out, explain, stamp, results, ctx, race, n_final, scorecard, best))
    print(f"wrote {a.out}: {len(games_out)} games, {sum(len(g['bets']) for g in games_out) + n_wx} paper bets "
          f"({n_wx} of them weather unders), {n_wl} watch-list notes, {n_bl} blend-tracker games, {n_tz} teaser legs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
