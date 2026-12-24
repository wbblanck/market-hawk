"""Re-judge every tested model change against ridge_v3 on "more likely to help than hurt" (Will, 2026-12-24).
Only games where a change picks the other side from ridge_v3 can change a record, so that is what is counted.
  python scripts/experiments/rejudge/rejudge.py > /tmp/rejudge.txt        (saved predictions only, 2025 never read)
Chance of helping: the win rate on switched games gets a bell-curve starting guess centred on 50%, whose width is estimated from how much all the
versions really differ (so the best of many tries is pulled back toward a coin flip)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tweaks"))
from tw import *
from math import erf
import eval_ideas as ei
P = ROOT / "data/processed"; d = pd.read_parquet(P / "tweak_table_oa.parquet"); assert 2025 not in set(d.season)
tp = pd.read_parquet(P / "tweak_preds.parquet").set_index("game_id"); tf = pd.read_parquet(P / "tft_preds.parquet").set_index("game_id")
phi = lambda z: .5 * (1 + erf(z / 2 ** .5))
def cands(t):
    C = {}
    for c in ("oa", "mkt", "oa_mkt", "win10", "w6", "wins", "xgb_huber_oa"): C[f"ridge: {c}" if c[0] != "x" else c] = tp[f"{c}__{t}"].reindex(d.game_id).to_numpy()
    e = d[t] - tp[f"ridge_v3__{t}"].to_numpy(); m = e.groupby(d.season).mean(); s = sorted(m.index)
    b2 = d.season.map({y: m[[z for z in s if z < y][-2:]].mean() for y in s if y >= 2010}); C["ridge: bias2"] = tp[f"ridge_v3__{t}"].to_numpy() + b2.to_numpy()
    bt = pd.read_parquet(P / f"bt_ridge_{t}.parquet"); C["ridge: earned50"] = bt.earned50.to_numpy(); C["ridge: earned"] = bt.earned.to_numpy(); C["ridge: line"] = bt.line.to_numpy()
    lg = pd.read_parquet(P / f"tree_lgbm_{t}.parquet").iloc[:, 0].to_numpy(); tt = tf[f"tft__{t}"].reindex(d.game_id).to_numpy(); om = tp[f"oa_mkt__{t}"].to_numpy()
    C["oa_mkt+lgbm"] = (om + lg) / 2; C["oa_mkt+tft"] = (om + tt) / 2; C["oa_mkt+lgbm+tft"] = (om + lg + tt) / 3
    for v in ("shallow", "deep"): C[f"xgb_{v}"] = pd.read_parquet(P / f"xv_3.4.1_xgb_v3_{v}_{t}.parquet").p.to_numpy()
    for m_ in [*ei.NAMES, *ei.BL]:
        for v in ei.V:
            if m_ == "ridge" and v == "base": continue
            if v.endswith("_base") and m_ not in ei.TREES and not (m_ in ei.BL and ei.TREES & set(ei.BL[m_])): continue
            q = ei.get(m_, v, t)
            if q is not None: C[f"{m_}: {v}"] = q.to_numpy(float)
    return {k: np.asarray(v, float) for k, v in C.items()}
PER = {"15-20": d.season.between(2015, 2020), "21-24": d.season.between(2021, 2024), "26": d.season == 2026}
def table(t):
    line = (d.spread_line if t == "margin" else d.total_line).to_numpy(float); act = d[t].to_numpy(float); base = tp[f"ridge_v3__{t}"].to_numpy(); R = []
    for n, p in cands(t).items():
        r = {"change": n}; W = L = 0
        for nm, mk in PER.items():
            ok = mk.to_numpy() & np.isfinite(p) & np.isfinite(line)
            if ok.sum() < .97 * mk.sum(): r["sw_" + nm] = None; continue
            sw = ok & (np.sign(p - line) != np.sign(base - line)) & (act != line); w = int((np.sign(p - line) == np.sign(act - line))[sw].sum()); l = int(sw.sum()) - w
            r["sw_" + nm] = (w, l); W += w; L += l
            ww = lambda q: (lambda k: 100 * (np.sign(q - line) == np.sign(act - line))[k].mean())(ok & (act != line))
            r["all_" + nm] = ww(p); r["base_" + nm] = ww(base)
            for thr in (2,):
                f = lambda q: (lambda k: (int((np.sign(q - line) == np.sign(act - line))[k].sum()), int(k.sum())))(ok & (act != line) & (np.abs(q - line) >= thr)); r["big_" + nm] = f(p); r["bigbase_" + nm] = f(base)
        mk = np.zeros(len(d), bool)
        for nm, m in PER.items():
            if r["sw_" + nm] is not None: mk |= m.to_numpy()
        ok = mk & np.isfinite(p); r.update(W=W, L=L, n=W + L, dmiss=(np.abs(p - act) - np.abs(base - act))[ok].mean()); R.append(r)
    R = pd.DataFrame(R); R["rate"] = R.W / R.n; se2 = .25 / R.n
    # how much do versions truly differ: marginal likelihood over a grid of widths (treats versions as independent, so it is generous)
    T = np.linspace(0, .08, 161); ll = [-.5 * (np.log(se2 + x * x) + (R.rate - .5) ** 2 / (se2 + x * x)).sum() for x in T]; R.attrs["tau"] = T[int(np.argmax(ll))]
    for nm, tau in (("chance", max(R.attrs["tau"], .01)), ("chance_wide", .03)):
        k = tau * tau / (tau * tau + se2); R[nm] = [phi((x - .5) * a / (v * a) ** .5) for x, a, v in zip(R.rate, k, se2)]
    return R
if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 40)
    for t in ("margin", "total"):
        R = table(t).sort_values("chance", ascending=False); R.to_pickle(f"/tmp/rejudge_{t}.pkl")
        print(f"\n===== {'spreads' if t == 'margin' else 'over/unders'}  versions {len(R)}  width of true differences {R.attrs['tau']:.3f}  switched-game total {R.W.sum()}-{R.L.sum()}")
        f = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x[0]}-{x[1]}"
        for _, r in R.iterrows():
            b = lambda k: "" if r["sw_" + k] is None else "{}-{} vs {}-{}".format(r["big_" + k][0], r["big_" + k][1] - r["big_" + k][0], r["bigbase_" + k][0], r["bigbase_" + k][1] - r["bigbase_" + k][0])
            print(f"{r.change:22s} sw {f(r['sw_15-20']):9s} {f(r['sw_21-24']):9s} {f(r['sw_26']):7s} | all {r.W}-{r.L} {100*r.rate:.1f}% | chance {100*r.chance:.0f}% wide {100*r.chance_wide:.0f}% | miss {r.dmiss:+.3f} | 2+pt 21-24 {b('21-24')} | 26 {b('26')} | 15-20 {b('15-20')}")
