"""Score LightGBM / TFT alone and blended (addendum in preregistration_tweaks.md)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
P = pd.read_parquet(ROOT / "data/processed/tweak_preds.parquet"); F = pd.read_parquet(ROOT / "data/processed/tft_preds.parquet")
assert (P.game_id.values == d.game_id.values).all() and (F.game_id.values == d.game_id.values).all()
new = {}
for t in ("margin", "total"):
    for c in ("ridge_v3", "oa_mkt"): new[f"{c}__{t}"] = P[f"{c}__{t}"].to_numpy()
    for c in ("xgb_v3", "lgbm"): new[f"{c}__{t}"] = pd.read_parquet(ROOT / f"data/processed/tree_{c}_{t}.parquet").iloc[:, 0].to_numpy()
    new[f"tft__{t}"] = F[f"tft__{t}"].to_numpy(); g_ = lambda *c: sum(new[f"{x}__{t}"] for x in c) / len(c)
    new[f"blend_rx3__{t}"] = g_("ridge_v3", "xgb_v3"); new[f"r_lgbm__{t}"] = g_("oa_mkt", "lgbm")
    new[f"r_tft__{t}"] = g_("oa_mkt", "tft"); new[f"r_lgbm_tft__{t}"] = g_("oa_mkt", "lgbm", "tft")
d = pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)
if __name__ == "__main__":
    g = d.season.astype(str) + "-" + d.week.astype(str)
    C = ["ridge_v3", "blend_rx3", "oa_mkt", "lgbm", "tft", "r_lgbm", "r_tft", "r_lgbm_tft"]
    for nm, m in (("2021-2024", d.season.between(2021, 2024)), ("2015-2024", d.season.between(2015, 2024)), ("2026 weeks 1-15", d.season == 2026)):
        for t, k in (("margin", "spread"), ("total", "total")):
            assert d.loc[m, [f"{c}__{t}" for c in C]].notna().all().all()
            E = {c: (d[f"{c}__{t}"] - d[t]).abs()[m] for c in C}
            line = ((d.spread_line if k == "spread" else d.total_line) - d[t]).abs()[m].mean()
            print(f"\n### {nm}, {'spreads' if k == 'spread' else 'over/unders'} ({m.sum()} games, line's average miss {line:.3f})\n")
            print("| model | average miss | vs ridge_v3 [95%] | seasons better | vs oa_mkt [95%] | record |\n|---|---|---|---|---|---|")
            for c in C:
                f = lambda b: "-" if b == c else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*bootstrap_diff(E[c], E[b], g[m]))
                n = (E[c] - E["ridge_v3"]).groupby(d.season[m]).mean()
                print(f"| {c} | {E[c].mean():.3f} | {f('ridge_v3')} | {(n < 0).sum()}/{len(n)} | {f('oa_mkt')} | {fmt(record(d, d[f'{c}__{t}'], k, mask=m))} |")
