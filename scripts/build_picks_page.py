"""Build the private paper-picks page (HTML) from a priced scratch DuckDB, with a plain-language
"why" dropdown under every game.

    python scripts/build_picks_page.py --db /tmp/picks.duckdb --out picks.html [--json picks.json]

Run after ``load_espn_odds.py`` and ``price_slate.py --record-bets`` on the same ``--db``. For every game the
dropdown refits ``ridge_v2`` (as of now, same rule as ``price_slate``), splits its margin and total prediction
into drivers (``nfl_market.models.explain``; contributions add up to the prediction) and compares model with
market. Paper only; the page says so and says what the model cannot see.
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

import picks_results
import picks_theme
from picks_theme import PAGE_CSS
from nfl_market.data.games import load_games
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


def explain_all(games_out: list[dict], as_of: pd.Timestamp) -> dict[str, dict]:
    """Refit ridge_v2 as of now and return drivers + raw facts per game id."""
    import price_slate as ps

    sched = load_games()
    ids = [g["id"] for g in games_out]
    test = sched[sched.game_id.isin(ids)].copy()
    test["home_score"] = np.nan
    test["away_score"] = np.nan
    test["label_available_at_utc"] = pd.NaT
    test = test.reset_index(drop=True)
    train = sched[sched["label_available_at_utc"].notna() & (sched["label_available_at_utc"] < as_of)]
    model = ps.make_model("ridge_v2").fit(train.reset_index(drop=True))
    C = contributions(model, test)
    R = raw_facts(model, test)
    res = {}
    for i, gid in enumerate(test.game_id):
        res[gid] = dict(
            margin=C["margin"].iloc[i].to_dict(), total=C["total"].iloc[i].to_dict(),
            facts={k: (None if pd.isna(v) else float(v)) for k, v in R.iloc[i].items()},
            sd_margin=float(model.inner_["margin"][1]), sd_total=float(model.inner_["total"][1]))
    return res


def _fact_line(group: str, g: dict, f: dict) -> str:
    h, a = g["home"], g["away"]
    v = lambda k: f.get(k)
    try:
        if group.startswith("Play-by-play"):
            return (f"Offence EPA per play over the last 8 games: {h} {v('home_off_epa_l8'):+.2f}, {a} {v('away_off_epa_l8'):+.2f}. "
                    f"Defence (lower is better): {h} {v('home_def_epa_l8'):+.2f}, {a} {v('away_def_epa_l8'):+.2f}.")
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
        if group.startswith("Rest"):
            return f"Days of rest: {h} {v('home_rest'):.0f}, {a} {v('away_rest'):.0f}. Home field is built into this group."
    except (TypeError, ValueError):
        return ""
    return ""


def why_html(g: dict, ex: dict) -> str:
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
    items = []
    for name, val in top_drivers(pd.Series(m), 3):
        toward = h if val > 0 else a
        fl = _fact_line(name, g, f)
        items.append(f"<li><b>{html.escape(name)}</b>: {abs(val):.1f} points toward {toward}. {html.escape(fl)}</li>")
    base = m["intercept"]
    parts.append(f"<ul>{''.join(items)}</ul><p class=\"fine\">Starting point: the average game in the training data is won by the home team by {base:.1f} points. "
                 "The drivers shown are the three biggest; the rest are small. The fair spread differs a little from the average margin because final margins bunch up on numbers like 3 and 7.</p>")
    # Total
    gap_t = g["fair_total"] - g["mkt_total"] if g["fair_total"] is not None else 0.0
    parts.append(f"<h4>How many points</h4><p>The model expects {pt:.1f} total points; the market has {g['mkt_total']:g}. "
                 + (f"The model is {pts(gap_t)} points {'higher' if gap_t > 0 else 'lower'}." if abs(gap_t) >= 0.5 else "They are within half a point.") + "</p>")
    items = []
    for name, val in top_drivers(pd.Series(t), 3):
        items.append(f"<li><b>{html.escape(name)}</b>: {'adds' if val > 0 else 'takes off'} {abs(val):.1f} points. {html.escape(_fact_line(name, g, f))}</li>")
    parts.append(f"<ul>{''.join(items)}</ul><p class=\"fine\">Starting point: the average game in the training data has {t['intercept']:.1f} total points.</p>")
    # Bets
    if g["bets"]:
        bl = "".join(f"<li><b>{html.escape(pick_text(b['market'], b['sel'], b['line'], g))} {odds(b['odds'])}</b>: the model gives it {b['p']*100:.0f}% to win. "
                     f"At that price you need {100/dec(b['odds']):.0f}% to break even, so the paper edge is {b['ev']*100:+.0f}% per unit staked.</li>" for b in g["bets"])
        parts.append(f"<h4>Why a paper bet</h4><ul>{bl}</ul>")
    big = abs(gap_s) >= 3 or abs(gap_t) >= 3
    parts.append("<p class=\"fine\">" + ("A gap this big usually means the market knows something the model does not, such as weather, an injury that is not a quarterback, "
                 "or a late lineup change. " if big else "") +
                 "The model cannot see weather, injuries beyond the listed starting quarterback, or anything from the 2025 season (held out on purpose). "
                 "It has not beaten the closing line in any backtest.</p>")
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
/* Live scores: ESPN's scoreboard fetched through the viewer's Firecrawl connector (the page itself cannot call ESPN). */
var ALIAS={LAR:'LA',WSH:'WAS'};
var stat=document.getElementById('livestat'),watching=null,mcp=null;
function note(t,btn){if(!stat)return;stat.textContent=t;if(btn){var b=document.createElement('button');b.type='button';b.textContent=btn.label;b.onclick=btn.fn;stat.appendChild(b);}}
function setMarker(card,kind,v){
  var st=card.querySelector('.strip[data-kind="'+kind+'"]');if(!st)return;
  var lo=parseFloat(st.dataset.lo),hi=parseFloat(st.dataset.hi),el=st.querySelector('.act');
  if(!el){el=document.createElement('div');el.className='act live';st.appendChild(el);}
  el.style.left=Math.min(98,Math.max(2,(v-lo)/(hi-lo)*100))+'%';
}
function apply(sb){
  var n=0;
  (sb.events||[]).forEach(function(ev){
    var comp=(ev.competitions||[])[0];if(!comp)return;
    var home,away;(comp.competitors||[]).forEach(function(c){var ab=(c.team||{}).abbreviation;ab=ALIAS[ab]||ab;if(c.homeAway==='home')home={ab:ab,s:+c.score};else away={ab:ab,s:+c.score};});
    if(!home||!away)return;
    var card=cards.filter(function(k){return k.dataset.home===home.ab&&k.dataset.away===away.ab;})[0];if(!card)return;
    var type=(ev.status||{}).type||{},span=card.querySelector('.final');if(!span)return;
    var line=away.ab+' '+away.s+', '+home.ab+' '+home.s;
    if(type.state==='in'){span.className='final live';span.textContent='Live: '+line+' · '+(type.shortDetail||'');
      setMarker(card,'spread',home.s-away.s);setMarker(card,'total',home.s+away.s);n++;}
    else if(type.state==='post'){span.className='final';span.textContent='Final: '+line;
      setMarker(card,'spread',home.s-away.s);setMarker(card,'total',home.s+away.s);
      [].forEach.call(card.querySelectorAll('.act.live'),function(e){e.classList.remove('live');});}
  });
  note(n?'Live scores update about every 2 minutes while games are on.':'No games in progress right now.');
}
function parse(res){
  var p=res&&res.payload;if(typeof p==='string'){try{p=JSON.parse(p);}catch(e){}}
  var raw=p&&p.rawHtml!==undefined?p.rawHtml:p;if(typeof raw==='string'){raw=JSON.parse(raw);}
  return raw;
}
var INPUT={url:'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?limit=100',formats:['rawHtml'],maxAge:0,objective:'Show live NFL scores on the paper-picks page'};
function onEvent(ev){
  if(ev.type==='data'){try{apply(parse(ev.result));}catch(e){note('Live scores could not be read this time.');}return;}
  var c=ev.error&&ev.error.code;
  if(c==='approval_required'||c==='not_in_manifest'||c==='consent_required')note('Live scores need your OK to use the Firecrawl connector.',{label:'Allow live scores',fn:function(){mcp.callTool('Firecrawl','firecrawl_scrape',INPUT).then(function(r){apply(parse(r));}).catch(function(){note('Live scores stay off.');});}});
  else if(c==='server_not_connected'||c==='selection_required')note('Add the Firecrawl connector in Settings, Connectors, to see live scores here.');
  else if(c==='needs_reauth')note('Reconnect Firecrawl in Settings, Connectors, to see live scores here.');
  else note('Live scores paused ('+(c||'error')+'). Final scores still appear after games end.');
}
function inWindow(){var now=Date.now();return cards.some(function(k){var t=Date.parse(k.dataset.kick);return now>t-600000&&now<t+16200000;});}
function sync(){
  if(!mcp)return;
  var want=inWindow();
  if(want&&!watching){note('Connecting for live scores…');watching=mcp.watchTool('Firecrawl','firecrawl_scrape',INPUT,onEvent,{refetchInterval:120000});}
  if(!want&&watching){watching();watching=null;note('');}
}
if(window.claude&&claude.use){claude.use('mcp').then(function(m){if(!m)return;mcp=m;sync();setInterval(sync,60000);}).catch(function(){});}
})();
"""


def build(games_out: list[dict], explain: dict[str, dict], stamp: str, results: str = "") -> str:
    now = pd.Timestamp.now(tz="UTC")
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
        gap_t = g["fair_total"] is not None and abs(g["fair_total"] - g["mkt_total"]) >= 3
        started = now >= kick - pd.Timedelta(minutes=15)
        bets = "".join(
            f'<div class="bet"><span class="pick">{html.escape(pick_text(b["market"], b["sel"], b["line"], g))}</span> '
            f'<span class="odds">{odds(b["odds"])}</span>'
            f'<span class="meta">Model {b["p"]*100:.1f}% to win · paper edge {b["ev"]*100:+.1f}% · 1 unit</span></div>' for b in g["bets"])
        if not bets and started:
            top = sorted(g["cand"], key=lambda z: -z["ev"])[:2]
            lean = "; ".join(f'{pick_text(c["market"], c["sel"], c["line"], g)} {odds(c["odds"])} (edge {c["ev"]*100:+.0f}%)' for c in top)
            bets = f'<span class="none">Inside the 15-minute pre-kickoff window, so no paper bet can be recorded. Model leaned {html.escape(lean)}.</span>'
        elif not bets:
            bets = '<span class="none">No paper bet (edge under 2%).</span>'
        why = ""
        if g["id"] in explain:
            why = f'<details class="why"><summary>Why the model says this</summary><div class="body">{why_html(g, explain[g["id"]])}</div></details>'
        fs = spread_text(g["home"], g["away"], g["fair_home_spread"]) if g["fair_home_spread"] is not None else "n/a"
        tags = (' <span class="tag gapbig">Big gap</span>' if gap_s or gap_t else "")
        spread_vals = (f'<span><i class="k d"></i>Model <b>{html.escape(fs)}</b></span>'
                       f'<span><i class="k m"></i>Market <b>{html.escape(spread_text(g["home"], g["away"], g["mkt_home_spread"]))}</b> {odds(g["mkt_spread_odds"])}</span>')
        total_vals = (f'<span><i class="k d"></i>Model <b>{g["fair_total"]:.1f}</b></span>'
                      f'<span><i class="k m"></i>Market <b>{g["mkt_total"]:g}</b></span>')
        cards.append(
            f'<article class="card" data-kick="{kick.isoformat()}" data-day="{day}" data-name="{g["away"]} at {g["home"]}" data-away="{g["away"]}" data-home="{g["home"]}">'
            f'<div class="ch"><span class="m">{g["away"]} @ {g["home"]}{tags}</span><span class="t">{day} · {tm}</span></div>'
            f'<span class="final" data-game="{g["id"]}"></span>'
            f'<div class="mk"><div class="name">Spread</div>{picks_theme.strip("spread", mdl_m, mkt_m, None, g["away"], g["home"])}<div class="vals">{spread_vals}</div></div>'
            f'<div class="mk"><div class="name">Total points</div>{picks_theme.strip("total", g["fair_total"], g["mkt_total"])}<div class="vals">{total_vals}</div></div>'
            f'<div class="bets">{bets}</div>{why}</article>')
    chips = '<button class="chip" type="button" data-day="all" aria-pressed="true">All games</button>' + "".join(
        f'<button class="chip" type="button" data-day="{d}" aria-pressed="false">{d}</button>' for d in days)
    nxt = next((g for g in games_out if pd.Timestamp(g["kick"]) > now), None)
    nxt_txt = f'{nxt["away"]} at {nxt["home"]}' if nxt else "No upcoming games on this page"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="claude:viewport-fit-sides" content="cover">
<title>Market Hawk</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap">
<style>{PAGE_CSS}</style></head><body><div class="wrap">
<header><p class="kicker">NFL paper picks</p><h1>Market Hawk</h1>
<p class="sub">Where the model and the market disagree, game by game. Each strip below is one number line: the market is the teal bar, the model is the orange dot, and after the game the result lands as a dark diamond.</p>
<p class="stamp">{html.escape(stamp)} Model ridge_v2 against DraftKings prices via ESPN. Paper bets are quarter-Kelly, capped at 1 unit on a 100-unit bankroll.</p></header>
<div class="warn"><b>Treat these as a test of the plumbing, not as betting advice.</b>
<p>In the 2015 to 2024 backtest the model is a little better than the old one but still not better than the closing line. It does not see weather or anything from the 2025 season (held out on purpose), and the injury data is whatever nflverse had at pricing time.</p>
<p>The edges below are far too large to be real in NFL markets. They mostly show where the market knows something the model does not.</p></div>
{results}
<section aria-labelledby="up"><h2 id="up">Upcoming</h2>
<div class="nextbar"><span class="lab">Next kickoff</span><b id="nextwho">{html.escape(nxt_txt)}</b><span class="cd" id="cd"></span></div>
<div class="chips" role="group" aria-label="Filter by day" style="margin:12px 0">{chips}</div>
<p class="livestat" id="livestat" aria-live="polite"></p>
<div class="legend" style="margin-bottom:10px"><span><i class="k d"></i>Model</span><span><i class="k m"></i>Market</span><span><i class="k a"></i>Result</span><span>Shaded stretch = the gap</span></div>
<div class="board">{''.join(cards)}</div></section>
<ul class="notes">
<li>Spreads and totals both come from ridge_v2, trained on 1999 to 2024 plus completed 2026 games.</li>
<li>The staking rules allow one side bet per game (spread or moneyline, whichever has the higher edge) plus one total. Underdog moneylines win that contest here, which is why no spread bets appear.</li>
<li>Prices move. A quote older than 3 hours is too stale to stake by the model's own rules, and no bet can be recorded within 15 minutes of kickoff, so re-run before each kickoff.</li>
</ul></div><script>{JS}</script></body></html>"""


def results_for(picks_dir: str, stamp: str) -> str:
    if not Path(picks_dir).is_dir():
        return picks_results.results_html([], stamp)
    from nfl_market.data.games import download_games

    scores = pd.read_csv(download_games(refresh=True))
    return picks_results.results_html(picks_results.grade(picks_results.load_ledger(picks_dir), scores), stamp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks-dir", default="/mnt/project-files/market-hawk/picks", help="folder of slate JSON files used to settle past picks")
    ap.add_argument("--json", default=None, help="also write the per-game data (spreads, totals, bets, drivers)")
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    games_out = collect(a.db)
    explain = explain_all(games_out, now)
    stamp = f"Updated {now.astimezone(ET).strftime('%a %b %-d at %-I:%M %p ET')}."
    if a.json:
        Path(a.json).write_text(json.dumps([dict(g, explain=explain.get(g["id"])) for g in games_out], indent=1, default=str))
    results = results_for(a.picks_dir, stamp)
    Path(a.out).write_text(build(games_out, explain, stamp, results))
    print(f"wrote {a.out}: {len(games_out)} games, {sum(len(g['bets']) for g in games_out)} paper bets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
