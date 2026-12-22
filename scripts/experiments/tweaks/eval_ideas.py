"""Score ideas 1 and 3 (preregistration_tweaks.md, addendum 2). python eval_ideas.py > ideas_eval.md
Each version is compared with the same model today. PASS = 2021-24 average miss better with the 95% interval below zero, better in 3 of 4 seasons,
and a higher win rate in both 2021-24 and 2026. BET = above 52.4% in both."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from qb_reaction import pred
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet"); g = d.season * 100 + d.week
M24, M26, LONG = d.season.between(2021, 2024), d.season == 2026, d.season.between(2015, 2024)
NAMES = ["ridge", "xgb", "huber", "lgbm", "tabpfn", "tft"]; V = ["base", "line", "qb", "both", "qb_base", "both_base"]
BL = {"ridge+xgb": ("ridge", "xgb"), "xgb+tabpfn": ("xgb", "tabpfn"), "ridge+tabpfn": ("ridge", "tabpfn"), "ridge+tft": ("ridge", "tft"), "all five": ("ridge", "xgb", "lgbm", "tabpfn", "tft")}
TREES = {"xgb", "huber", "lgbm"}
def get(m, v, t):
    if m in BL:                                    # a blend's qb_base/both_base uses that version for its tree parts and qb/both for the others
        ps = [get(k, v if k in TREES or not v.endswith("_base") else v[:-5], t) for k in BL[m]]
        return None if any(p is None for p in ps) else sum(ps) / len(ps)
    try: return pred(m, v, t).reindex(d.game_id).reset_index(drop=True).astype(float)
    except (FileNotFoundError, KeyError): return None
out = []; tried = 0
for t, k, ln in (("margin", "spread", "spread_line"), ("total", "total", "total_line")):
    for m in [*NAMES, *BL]:
        b = get(m, "base", t)
        if b is None: continue
        for v in V:
            p = b if v == "base" else get(m, v, t)
            if p is None or (v.endswith("_base") and m not in TREES and not (m in BL and TREES & set(BL[m]))): continue
            e, eb = (p - d[t]).abs(), (b - d[t]).abs(); r = {}
            for nm, mk in (("24", M24), ("26", M26), ("L", LONG)):
                ok = mk & p.notna() & b.notna(); full = ok.sum() == mk.sum()
                r[nm] = record(d, p, k, mask=ok) if full else None
                r["d" + nm] = bootstrap_diff(e[ok], eb[ok], g[ok]) if full and v != "base" else None
            yrs = sum((e - eb)[d.season == y].mean() < 0 for y in range(2021, 2025))
            rb24, rb26 = record(d, b, k, mask=M24), record(d, b, k, mask=M26); fl = int((np.sign(p - d[ln]) != np.sign(b - d[ln]))[M24].sum())
            if v != "base": tried += 1
            ps = v != "base" and r["d24"][2] < 0 and yrs >= 3 and r["24"]["win"] > rb24["win"] and r["26"]["win"] > rb26["win"]
            bet = min(r["24"]["win"], r["26"]["win"]) > (0.5238 if r["24"]["win"] < 1.5 else 52.38)
            out.append(dict(bet=k, model=m, version=v, mae24=e[M24].mean(), diff24=r["d24"], yrs=yrs, rec24=r["24"], rec26=r["26"], recL=r["L"], diffL=r["dL"], mae26=e[M26].mean(), flips=fl, PASS=ps, BET=bet))
if __name__ == "__main__":
    f = lambda x: "" if x is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*x); q = lambda r: "" if r is None else fmt(r)
    for k in ("spread", "total"):
        print(f"\n### {'Spreads' if k == 'spread' else 'Over/unders'}\n\n| model | version | 2021-24 record | 2026 record | miss 2021-24 | vs today [95%] | seasons better | picks flipped 2021-24 | miss 2026 | 2015-24 record | vs today 2015-24 | pass | above 52.4% in both |\n|" + "---|" * 13)
        for r in out:
            if r["bet"] == k:
                print(f"| {r['model']} | {r['version']} | {q(r['rec24'])} | {q(r['rec26'])} | {r['mae24']:.3f} | {f(r['diff24'])} | {'' if r['version'] == 'base' else str(r['yrs']) + '/4'} | {r['flips']} | {r['mae26']:.3f} | {q(r['recL'])} | {f(r['diffL'])} | {'PASS' if r['PASS'] else ''} | {'YES' if r['BET'] else ''} |")
    print(f"\n{tried} versions scored ({sum(r['PASS'] for r in out)} pass, {sum(r['BET'] for r in out if r['version'] != 'base')} new ones above 52.4% in both periods).")
