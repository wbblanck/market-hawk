"""Look and shared pieces of the picks page: styles, the "gap strip" and the ledger curve.

The gap strip is one horizontal number line per market. The market's number is a teal bar, the
model's is a vermilion dot, the stretch between them is shaded, and after the game the actual
result lands on the same line as a dark diamond, so it is visible who was closer.
"""
from __future__ import annotations

import html
import math

PAGE_CSS = """
/* Layout: one column of cards on a phone, two on a wide screen; the gap strip is the signature element. */
:root{--bg:#dde8e4;--bg-grid:rgba(11,36,32,.05);--card:#ffffff;--ink:#0b2420;--ink-2:#31504a;--muted:#587069;--line:#bccdc8;
--model:#e5441d;--model-soft:rgba(229,68,29,.22);--market:#00808c;--market-soft:rgba(0,128,140,.2);--ok:#0a7a4f;--warn-bg:#fff1c9;--warn-fg:#573a00;--chip:#cbdad5;--on-ink:#ffffff;--shadow:0 1px 0 rgba(11,36,32,.06),0 6px 18px -10px rgba(11,36,32,.28);
--display:"Newsreader",Georgia,"Times New Roman",serif;--body:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#070f0c;--bg-grid:rgba(190,235,222,.05);--card:#0f1b17;--ink:#ecf5f2;--ink-2:#b7ccc6;--muted:#86a09a;--line:#21352e;
--model:#ff7048;--model-soft:rgba(255,112,72,.26);--market:#2fd3d9;--market-soft:rgba(47,211,217,.2);--ok:#58d9a0;--warn-bg:#2d220d;--warn-fg:#f3d58a;--chip:#18291f;--on-ink:#06110d;--shadow:0 0 0 rgba(0,0,0,0);color-scheme:dark}}
:root[data-theme="dark"]{--bg:#070f0c;--bg-grid:rgba(190,235,222,.05);--card:#0f1b17;--ink:#ecf5f2;--ink-2:#b7ccc6;--muted:#86a09a;--line:#21352e;
--model:#ff7048;--model-soft:rgba(255,112,72,.26);--market:#2fd3d9;--market-soft:rgba(47,211,217,.2);--ok:#58d9a0;--warn-bg:#2d220d;--warn-fg:#f3d58a;--chip:#18291f;--on-ink:#06110d;--shadow:0 0 0 rgba(0,0,0,0);color-scheme:dark}
body{background-color:var(--bg);background-image:linear-gradient(var(--bg-grid) 1px,transparent 1px),linear-gradient(90deg,var(--bg-grid) 1px,transparent 1px);background-size:28px 28px;color:var(--ink);font-family:var(--body);line-height:1.5;margin:0}
.wrap{max-width:1080px;margin:0 auto;padding-block:26px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:22px}
.wrap>*{min-width:0}
h1{font-family:var(--display);font-weight:600;font-size:clamp(2rem,6vw,3rem);line-height:1;margin:0;letter-spacing:-.015em;text-wrap:balance}
h2{font-family:var(--display);font-weight:600;font-size:1.45rem;margin:0 0 8px;letter-spacing:-.01em}
.kicker{font-family:var(--mono);font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--model);margin:0 0 8px;font-weight:500}
.sub{color:var(--ink-2);margin:10px 0 0;max-width:62ch}
.stamp{font-family:var(--mono);font-size:.76rem;color:var(--muted);margin-top:8px}
.warn{background:var(--warn-bg);color:var(--warn-fg);border-radius:6px;padding:12px 14px;max-width:82ch;font-size:.92rem}
.warn b{display:block;margin-bottom:2px}.warn p{margin:6px 0 0}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.82rem;color:var(--ink-2);align-items:center}
.k{display:inline-block;vertical-align:-2px;margin-right:6px}
.k.m{width:4px;height:14px;background:var(--market);border-radius:1px}
.k.d{width:11px;height:11px;border-radius:50%;background:var(--model)}
.k.a{width:10px;height:10px;background:var(--ink);transform:rotate(45deg);margin-right:8px;vertical-align:0}
.nextbar{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:baseline;border-top:2px solid var(--ink);border-bottom:1px solid var(--line);padding:10px 0}
.nextbar .lab{font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.nextbar b{font-family:var(--display);font-size:1.25rem;font-weight:600}
.nextbar .cd{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--model)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font:inherit;font-size:.82rem;border:1px solid var(--line);background:var(--chip);color:var(--ink);padding:5px 12px;border-radius:99px;cursor:pointer;min-height:34px}
.chip[aria-pressed="true"]{background:var(--market);color:var(--on-ink);border-color:var(--market);font-weight:600}
.chip:focus-visible,summary:focus-visible{outline:2px solid var(--model);outline-offset:2px}
.board{display:grid;grid-template-columns:1fr;gap:12px}
@media (min-width:900px){.board{grid-template-columns:1fr 1fr;align-items:start}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;min-width:0;box-shadow:var(--shadow)}
.card[hidden]{display:none}
.ch{display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap}
.ch .m{font-family:var(--display);font-size:1.3rem;font-weight:600}
.ch .t{font-family:var(--mono);font-size:.76rem;color:var(--muted)}
.final{display:block;font-family:var(--mono);font-size:.78rem;color:var(--ok);font-weight:500}
.final:empty{display:none}
.tag{display:inline-block;font-family:var(--mono);font-size:.66rem;letter-spacing:.06em;text-transform:uppercase;border:1px solid var(--line);border-radius:3px;padding:1px 6px;color:var(--muted);margin-left:6px}
.tag.gapbig{border-color:var(--model);color:var(--model);font-weight:600}
.mk{margin-top:12px}
.mk .name{font-family:var(--mono);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.strip{position:relative;height:40px;margin:6px 0 2px}
.strip .track{position:absolute;left:0;right:0;top:19px;height:2px;background:var(--muted);opacity:.45}
.strip .zero{position:absolute;top:11px;width:1px;height:18px;background:var(--muted)}
.strip .fill{position:absolute;top:14px;height:12px;background:linear-gradient(90deg,var(--model-soft),var(--market-soft));border-radius:2px}
.strip .mkt{position:absolute;top:8px;width:4px;height:24px;margin-left:-2px;background:var(--market);border-radius:1px}
.strip .mdl{position:absolute;top:13px;width:14px;height:14px;margin-left:-7px;background:var(--model);border-radius:50%;border:2px solid var(--card);box-sizing:border-box;width:16px;height:16px;margin-left:-8px;top:12px}
.strip .act{position:absolute;top:11px;width:14px;height:14px;margin-left:-7px;background:var(--ink);transform:rotate(45deg);border:2px solid var(--card);box-sizing:border-box}
.strip .end{position:absolute;top:30px;font-family:var(--mono);font-size:.66rem;color:var(--muted)}
.strip .end.l{left:0}.strip .end.r{right:0}
.vals{display:flex;flex-wrap:wrap;gap:2px 16px;font-size:.84rem;color:var(--ink-2);font-variant-numeric:tabular-nums}
.vals b{color:var(--ink);font-weight:600}
.bets{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
.bet{display:flex;flex-wrap:wrap;gap:2px 8px;align-items:baseline}.bet+.bet{margin-top:6px}
.bet .pick{font-weight:600}.bet .odds{font-family:var(--mono);font-size:.88rem}
.bet .meta{flex-basis:100%;font-size:.78rem;color:var(--muted)}
.none{color:var(--muted);font-size:.84rem}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;border:2px solid var(--ink);box-sizing:border-box;vertical-align:-1px;margin-right:6px}
.dot.w{background:var(--ink)}.dot.p{background:linear-gradient(90deg,var(--ink) 50%,transparent 50%)}
details.why{margin-top:10px}
details.why summary{cursor:pointer;color:var(--market);font-weight:600;font-size:.88rem;padding:8px 0;min-height:24px}
details .body{padding:2px 0 4px;max-width:78ch;font-size:.9rem}
details h4{font-family:var(--display);font-size:1.02rem;margin:14px 0 2px}
details p{margin:4px 0}details ul{margin:4px 0;padding-left:20px}details li+li{margin-top:4px}
.fine{color:var(--muted);font-size:.82rem}
.results{display:grid;gap:12px}
.ledger{display:grid;grid-template-columns:1fr;gap:10px 24px;align-items:center}
@media (min-width:760px){.ledger{grid-template-columns:minmax(0,1fr) minmax(0,1.3fr)}}
.rec{font-family:var(--display);font-size:2.4rem;font-weight:600;line-height:1}
.rec small{font-family:var(--mono);font-size:.78rem;font-weight:400;color:var(--muted);margin-left:8px}
.units{font-family:var(--mono);font-size:1.05rem;margin-top:4px}
svg.curve{width:100%;max-width:440px;height:auto;display:block;overflow:visible}
svg.curve .zl{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3}
svg.curve .ln{fill:none;stroke:var(--ink);stroke-width:2}
svg.curve .ar{fill:var(--market-soft)}
svg.curve .pt{fill:var(--card);stroke:var(--ink);stroke-width:2}
svg.curve .pt.w{fill:var(--ink)}
svg.curve text{font-family:var(--mono);font-size:10px;fill:var(--muted)}
.fin summary{cursor:pointer;font-weight:600;padding:8px 0;color:var(--market)}
.notes{color:var(--muted);font-size:.86rem;max-width:80ch;padding-left:18px}.notes li+li{margin-top:4px}
.drv{margin:6px 0 10px}
.drv .dh{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:6px}
.dr{margin:7px 0}
.dr .dn{display:flex;justify-content:space-between;gap:10px;font-size:.84rem}
.dr .dv{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--ink)}
.db{position:relative;height:12px;background:var(--chip);border-radius:3px;margin-top:3px}
.db .dz{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--muted)}
.db .bar{position:absolute;top:2px;bottom:2px;background:var(--model);border-radius:2px}
.fact{color:var(--muted);font-size:.8rem;margin:2px 0 0}
.sumline{font-size:.9rem;margin:2px 0 6px}
.status{margin-left:6px}
.tag.st.open{color:var(--ok);border-color:var(--ok)}
.tag.st.locked,.tag.st.wait{color:var(--ink-2)}
.tag.st.final{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.weeks{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0}
.wk{border:1px solid var(--line);background:var(--card);border-radius:6px;padding:6px 12px;min-width:0}
.wk b{font-family:var(--display);font-size:1.05rem;font-weight:600}
.wk span{display:block;font-family:var(--mono);font-size:.76rem;color:var(--muted);font-variant-numeric:tabular-nums}
details.missed{margin-top:8px;border-top:1px dashed var(--line);padding-top:6px}
details.missed summary{cursor:pointer;font-size:.84rem;font-weight:600;color:var(--model);padding:4px 0}
details.missed p{margin:4px 0;font-size:.84rem;color:var(--ink-2)}
details.how{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:2px 16px}
details.how summary{cursor:pointer;font-weight:600;padding:12px 0;color:var(--market)}
details.how p,details.how li{font-size:.9rem;color:var(--ink-2);max-width:72ch}
details.how ul{padding-left:18px}
.score{display:grid;gap:4px}
.srow{display:grid;grid-template-columns:7.2rem minmax(0,1fr) 3.2rem;gap:8px;align-items:center;font-size:.82rem}
.srow .nm{font-family:var(--mono);font-size:.74rem;color:var(--ink-2);overflow-wrap:anywhere}
.srow .pl{position:relative;height:18px}
.srow .pl::before{content:"";position:absolute;left:0;right:0;top:8px;height:2px;background:var(--line)}
.srow .pt{position:absolute;top:3px;width:12px;height:12px;margin-left:-6px;border-radius:50%;border:2px solid var(--ink);background:var(--card);box-sizing:border-box}
.srow.me .pt{background:var(--model);border-color:var(--model)}
.srow .mk2{position:absolute;top:0;bottom:0;width:2px;background:var(--market)}
.srow .vv{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right}
.score h4{font-family:var(--display);font-size:1.02rem;margin:12px 0 4px}
.heat{width:100%;border-collapse:separate;border-spacing:0 3px;font-variant-numeric:tabular-nums}
.heat th{font-family:var(--mono);font-size:.64rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);text-align:left;font-weight:500;padding:0 6px 2px}
.heat td{padding:6px;font-size:.88rem;vertical-align:middle;background:var(--card)}
.heat td:first-child{border-radius:6px 0 0 6px;border:1px solid var(--line);border-right:0}
.heat td:last-child{border-radius:0 6px 6px 0}
.heat a{color:var(--ink);text-decoration:none;font-family:var(--display);font-size:1.02rem;font-weight:600}
.heat a:focus-visible{outline:2px solid var(--model);outline-offset:2px}
.heat .t{display:block;font-family:var(--mono);font-size:.66rem;color:var(--muted);font-weight:400}
.heat td.h{background-image:linear-gradient(var(--hc),var(--hc));text-align:center}
.heat td.h b{display:block;font-weight:600}
.heat td.h i{display:block;font-style:normal;font-family:var(--mono);font-size:.62rem;color:var(--ink-2);opacity:.85}
.heat td.n{text-align:center;color:var(--muted)}
.heat-wrap{overflow-x:auto}
@media (prefers-reduced-motion:no-preference){.card{transition:border-color .15s}.card:hover{border-color:var(--ink-2)}}
"""


def _pos(v: float, lo: float, hi: float) -> float:
    return min(98.0, max(2.0, (v - lo) / (hi - lo) * 100))


def strip(kind: str, model: float | None, market: float, actual: float | None = None,
          away: str = "", home: str = "") -> str:
    """HTML for one gap strip. Spread values are the home margin (home points minus away points);
    total values are points. ``model`` may be None when the model had no fair line."""
    vals = [v for v in (model, market, actual) if v is not None]
    if kind == "spread":
        vals.append(0.0)
        lo, hi = min(vals) - 2.5, max(vals) + 2.5
        span = max(hi - lo, 14.0)
    else:
        lo, hi = min(vals) - 4.0, max(vals) + 4.0
        span = max(hi - lo, 14.0)
    mid = (lo + hi) / 2
    lo, hi = mid - span / 2, mid + span / 2
    parts = ['<div class="strip" aria-hidden="true"><div class="track"></div>']
    if kind == "spread":
        parts.append(f'<div class="zero" style="left:{_pos(0, lo, hi):.1f}%"></div>')
    if model is not None:
        a, b = sorted((_pos(model, lo, hi), _pos(market, lo, hi)))
        parts.append(f'<div class="fill" style="left:{a:.1f}%;width:{b - a:.1f}%"></div>')
    parts.append(f'<div class="mkt" style="left:{_pos(market, lo, hi):.1f}%"></div>')
    if model is not None:
        parts.append(f'<div class="mdl" style="left:{_pos(model, lo, hi):.1f}%"></div>')
    if actual is not None:
        parts.append(f'<div class="act" style="left:{_pos(actual, lo, hi):.1f}%"></div>')
    if kind == "spread":
        parts.append(f'<span class="end l">{html.escape(away)} favoured</span><span class="end r">{html.escape(home)} favoured</span>')
    else:
        parts.append(f'<span class="end l">{lo:.0f}</span><span class="end r">{hi:.0f}</span>')
    parts.append("</div>")
    return "".join(parts)


LEDGER_TAP_CSS = """
svg.curve .pt.on{stroke:var(--model);stroke-width:3}
svg.curve .hit{fill:transparent;stroke:none;cursor:pointer;-webkit-tap-highlight-color:transparent}
svg.curve .hit:focus{outline:none}
svg.curve .hit:focus-visible+.pt{stroke:var(--model);stroke-width:3}
.ptinfo{font-family:var(--mono);font-size:.82rem;color:var(--ink-2);margin:6px 0 0;min-height:2.6em}
"""

# Tap (phone) or hover (desktop) a dot to show that bet under the chart. Self-contained so
# results-only refreshes, which replace just the Results section, carry it along.
LEDGER_TAP_JS = """(function(){var s=document.currentScript,box=s.parentNode,info=box.querySelector('.ptinfo');
var dots=box.querySelectorAll('svg.curve .pt');function show(h){var i=+h.getAttribute('data-i');
dots.forEach(function(d,j){d.classList.toggle('on',j===i)});info.textContent=h.getAttribute('data-bet');}
box.querySelectorAll('svg.curve .hit').forEach(function(h){['click','mouseenter','focus'].forEach(function(e){
h.addEventListener(e,function(){show(h)})});h.addEventListener('keydown',function(e){
if(e.key==='Enter'||e.key===' '){e.preventDefault();show(h)}})});})();"""


def ledger_svg(points: list[tuple]) -> str:
    """Cumulative paper units after each settled bet. points: (label, pnl, won[, detail]).

    With a detail string (plain text, escaped here) each dot can be tapped or hovered to show
    that bet under the chart."""
    if not points:
        return ""
    cum, run = [], 0.0
    for p in points:
        run += p[1]
        cum.append(run)
    W, H, padl, padr, padt, padb = 320.0, 110.0, 8.0, 34.0, 12.0, 16.0
    ys = [0.0] + cum
    lo, hi = min(ys) - 0.5, max(ys) + 0.5
    n = len(ys)

    def X(i: int) -> float:
        return padl + (W - padl - padr) * (i / (n - 1) if n > 1 else 0)

    def Y(v: float) -> float:
        return padt + (H - padt - padb) * (1 - (v - lo) / (hi - lo))

    tap = all(len(p) > 3 and p[3] for p in points)
    # Hit circles are larger than the dots for fingers, but never wider than the gap between dots.
    hit_r = min(11.0, max(5.0, (X(1) - X(0)) / 2)) if n > 1 else 11.0
    dots = []
    for i, p in enumerate(points):
        cx, cy = X(i + 1), Y(cum[i])
        if tap:
            info = f"Bet {i + 1}: {p[3]} · running {cum[i]:+.2f}u"
            dots.append(f'<circle class="hit" data-i="{i}" cx="{cx:.1f}" cy="{cy:.1f}" r="{hit_r:.1f}" tabindex="0" role="button" '
                        f'aria-label="{html.escape(info)}" data-bet="{html.escape(info)}"><title>{html.escape(info)}</title></circle>')
        dots.append(f'<circle class="pt{" w" if p[2] else ""}" cx="{cx:.1f}" cy="{cy:.1f}" r="4" pointer-events="none"/>')
    pts_ = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ys))
    area = f"{X(0):.1f},{Y(0):.1f} " + pts_ + f" {X(n - 1):.1f},{Y(0):.1f}"
    end = cum[-1]
    svg = (f'<svg class="curve" viewBox="0 0 {W:.0f} {H:.0f}" role="{"group" if tap else "img"}" aria-label="Cumulative paper units after each bet, ending at {end:+.2f}">'
           f'<line class="zl" x1="{padl}" x2="{W - padr + 6:.0f}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>'
           f'<polygon class="ar" points="{area}"/><polyline class="ln" points="{pts_}"/>{"".join(dots)}'
           f'<text x="{W - padr + 10:.0f}" y="{Y(end) + 3:.1f}">{end:+.1f}u</text>'
           f'<text x="{padl}" y="{H - 2:.0f}">start</text><text x="{W - padr:.0f}" y="{H - 2:.0f}" text-anchor="end">bet {len(points)}</text></svg>')
    if not tap:
        return svg
    return (f'<div class="ledgerchart"><style>{LEDGER_TAP_CSS}</style>{svg}'
            '<p class="ptinfo" aria-live="polite">Tap a dot to see that paper bet.</p>'
            f'<script>{LEDGER_TAP_JS}</script></div>')


def fmt_margin_spread(home: str, away: str, home_spread: float | None) -> str:
    if home_spread is None or (isinstance(home_spread, float) and math.isnan(home_spread)):
        return "n/a"
    r = round(home_spread, 1)
    if r < 0:
        return f"{home} {r:g}"
    if r > 0:
        return f"{away} -{abs(r):g}"
    return "PK"


def driver_bars(rows: list[tuple[str, float, str]], left: str, right: str, unit: str = "points") -> str:
    """Diverging bars for the drivers behind a prediction. rows: (name, value, fact line).
    Bars to the right push toward ``right`` (home / more points), to the left toward ``left``."""
    if not rows:
        return ""
    top = max(abs(v) for _, v, _ in rows) or 1.0
    out = [f'<div class="drv"><div class="dh"><span>&larr; {html.escape(left)}</span><span>{html.escape(right)} &rarr;</span></div>']
    for name, v, fact in rows:
        w = abs(v) / top * 48
        left_pct = 50 if v >= 0 else 50 - w
        short = name.split(" (")[0]
        out.append(f'<div class="dr"><div class="dn"><span>{html.escape(short)}</span><span class="dv">{v:+.1f}</span></div>'
                   f'<div class="db"><div class="dz"></div><div class="bar" style="left:{left_pct:.1f}%;width:{w:.1f}%"></div></div>'
                   + (f'<p class="fact">{html.escape(fact)}</p>' if fact else "") + "</div>")
    out.append("</div>")
    return "".join(out)


def parse_scorecard(md: str) -> tuple[list[dict], str | None]:
    """Pooled table from docs/results/step3_walkforward.md: rows of model metrics, plus the benchmark row id."""
    rows, header, on = [], None, False
    for line in md.splitlines():
        if line.startswith("## Pooled"):
            on = True
            continue
        if on and line.startswith("##"):
            break
        if on and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not set(cells[0]) <= set("-: "):
                d = dict(zip(header, cells))
                rows.append(d)
    return rows, None


def scorecard_html(md: str) -> str:
    rows, _ = parse_scorecard(md)
    if not rows:
        return ""

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    bench = next((r for r in rows if r["model_id"].startswith("BENCHMARK")), None)
    models = [r for r in rows if not r["model_id"].startswith("BENCHMARK")]
    blocks, best_beats = [], []
    for key, title in (("mae_margin", "Spread: average miss in points"), ("mae_total", "Total: average miss in points")):
        vals = [(r["model_id"], num(r.get(key))) for r in models if num(r.get(key)) is not None]
        mk = num(bench.get(key)) if bench else None
        allv = [v for _, v in vals] + ([mk] if mk is not None else [])
        lo, hi = min(allv) - 0.15, max(allv) + 0.15
        pos = lambda v: (v - lo) / (hi - lo) * 100  # noqa: E731
        rws = []
        for name, v in sorted(vals, key=lambda t: t[1]):
            me = " me" if name == "ridge_v2" else ""
            mk_el = f'<div class="mk2" style="left:{pos(mk):.1f}%"></div>' if mk is not None else ""
            rws.append(f'<div class="srow{me}"><span class="nm">{html.escape(name)}</span><div class="pl">{mk_el}'
                       f'<div class="pt" style="left:{pos(v):.1f}%"></div></div><span class="vv">{v:.2f}</span></div>')
        if mk is not None:
            best_beats.append(any(v < mk for _, v in vals))
        blocks.append(f'<h4>{title}</h4><div class="score">{"".join(rws)}</div>')
    verdict = ("The teal line is the nflverse betting line. No model sits to its left, so none has beaten the market yet."
               if bench and not any(best_beats) else "The teal line is the nflverse betting line.")
    return ('<section aria-labelledby="sc"><h2 id="sc">How the models compare</h2>'
            '<div class="card"><p class="fine">Backtest over 2015 to 2024, about 2,700 games, each model re-fit week by week using only earlier games. '
            'Lower is better; the scale starts near the best score, so gaps look bigger than they are. '
            f'{verdict} ridge_v2, the model behind these picks, is highlighted.</p>' + "".join(blocks) + '</div></section>')


# ---- team logos -------------------------------------------------------------
import team_logos  # noqa: E402


def _tk(abbr: str) -> str:
    abbr = str(abbr).upper()
    return team_logos.ALIASES.get(abbr, abbr)


def logo_defs() -> str:
    """One hidden <svg> holding every logo as a <symbol>; cards reference them with <use>."""
    syms = "".join(f'<symbol id="lg-{k}" viewBox="{vb}">{svg}</symbol>' for k, (vb, svg) in team_logos.LOGOS.items())
    return f'<svg width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>{syms}</defs></svg>'


def logo(abbr: str, cls: str = "lg") -> str:
    k = _tk(abbr)
    if k not in team_logos.LOGOS:
        return ""
    return f'<svg class="{cls}" aria-hidden="true" focusable="false"><use href="#lg-{k}"/></svg>'


def matchup(away: str, home: str, lean: str | None = None) -> str:
    """Big logo tiles for both teams. `lean` is 'away' or 'home': the side the model likes more than the market does."""
    def side(ab: str, which: str) -> str:
        c = team_logos.COLORS.get(_tk(ab), "#888")
        on = ' lean' if lean == which else ''
        badge = '<span class="lb">Model leans</span>' if lean == which else ''
        return (f'<div class="tm{on}" style="--tc:{c}"><span class="tile">{logo(ab)}</span>'
                f'<b>{ab}</b>{badge}</div>')
    return f'<div class="mu">{side(away, "away")}<span class="at">@</span>{side(home, "home")}</div>'


LOGO_CSS = """
.mu{display:flex;align-items:flex-start;justify-content:center;gap:12px;margin:2px 0 4px}
.mu .at{font-family:var(--mono);font-size:.8rem;color:var(--muted);align-self:center;padding-top:0}
.tm{display:flex;flex-direction:column;align-items:center;gap:4px;flex:1;max-width:150px;min-width:0}
.tm b{font-family:var(--display);font-size:1.05rem;font-weight:600}
.tile{display:flex;align-items:center;justify-content:center;width:100%;aspect-ratio:1.5/1;border-radius:10px;
  background:color-mix(in srgb,var(--tc) 13%,var(--card));border:1px solid color-mix(in srgb,var(--tc) 30%,var(--line))}
.tm.lean .tile{border-color:var(--model);border-width:2px;box-shadow:0 0 0 3px color-mix(in srgb,var(--model) 18%,transparent)}
.lg{width:62%;height:78%;max-width:84px;max-height:84px;display:block}
.lb{font-family:var(--mono);font-size:.62rem;letter-spacing:.06em;text-transform:uppercase;font-weight:600;color:#fff;background:var(--model);border-radius:3px;padding:1px 6px}
.lgp{display:inline-flex;gap:3px;margin-right:8px;vertical-align:middle}
.lg.lgs{width:24px;height:24px;max-width:none;max-height:none;flex:none}
.heat td a{white-space:nowrap;display:inline-flex;align-items:center}
.ch.top{align-items:center}
@media (max-width:420px){.tm{max-width:42%}.lg{width:58%}}
"""
PAGE_CSS += LOGO_CSS


import matchup_context  # noqa: E402

PAGE_CSS += matchup_context.CTX_CSS
