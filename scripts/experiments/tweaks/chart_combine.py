"""Win-rate chart for LightGBM / TFT blends: rows = 2021-2024 and 2026, columns = spreads and over/unders."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from eval_combine import d, record, np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = [("ridge_v3", "Current picks model (ridge_v3)"), ("blend_rx3", "Current blend (ridge + XGBoost)"), ("oa_mkt", "Tweaked ridge"), ("lgbm", "LightGBM alone"), ("tft", "TFT alone"),
     ("r_lgbm", "Tweaked ridge + LightGBM"), ("r_tft", "Tweaked ridge + TFT"), ("r_lgbm_tft", "All three")]
fig, ax = plt.subplots(2, 2, figsize=(13, 8.4), sharey=True, dpi=160)
for i, (nm, m) in enumerate((("2021-2024", d.season.between(2021, 2024)), ("2026, weeks 1-15", d.season == 2026))):
    for j, (k, t, ti) in enumerate((("spread", "margin", "Spreads"), ("total", "total", "Over/unders"))):
        a = ax[i, j]; R = [record(d, d[f"{c}__{t}"], k, mask=m) for c, _ in N]; b = 98 / np.sqrt(R[0]["n"])
        a.axvspan(50 - b, 50 + b, color="#e9e9e9", zorder=0); a.axvline(52.38, color="#ec4647", lw=1.5, zorder=1)
        for y, ((c, _), r) in enumerate(zip(N, R)):
            p = r["win"] * 100; e = 196 * np.sqrt(r["win"] * (1 - r["win"]) / r["n"])
            a.errorbar(p, y, xerr=e, fmt="o", ms=7, lw=1.5, color="#191919" if y < 2 else "#257de0", zorder=3)
            a.text(63, y, f"{r['w']}-{r['l']}  {p:.1f}%  {100 * r['roi']:+.1f}%", va="center", fontsize=9, color="#191919")
        a.text(63, -0.95, "record, win rate, profit per bet", fontsize=8, color="#666666", va="center")
        a.text(52.7, 7.75, "break-even 52.4%", color="#ec4647", fontsize=8.5, va="center")
        a.set_yticks(range(len(N)), [x for _, x in N], fontsize=9.5); a.set_xlim(37, 74); a.set_ylim(8.1, -1.3)
        a.set_xticks([40, 45, 50, 55, 60], [f"{x}%" for x in (40, 45, 50, 55, 60)]); a.tick_params(axis="y", length=0)
        a.set_title(f"{ti}, {nm} ({int(m.sum()):,} games)", loc="left", fontsize=11); a.spines[["top", "right", "left"]].set_visible(False)
fig.supxlabel("Win rate against the closing line, with 95% range. Grey band = what coin flipping gives.", fontsize=9, color="#666666")
plt.tight_layout(); fig.savefig("/mnt/project-files/market-hawk/tweaks/lgbm_tft_winrate.png", facecolor="white")
