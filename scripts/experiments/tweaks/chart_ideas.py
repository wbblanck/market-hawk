"""Win rate today vs with both ideas (closing-line training + quarterback ratings). Rows = 2021-2024 and 2026, columns = spreads and over/unders."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from eval_ideas import d, get, record, np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = [("ridge", "Ridge (picks model)"), ("xgb", "XGBoost"), ("lgbm", "LightGBM"), ("tabpfn", "TabPFN"), ("tft", "TFT"), ("ridge+tabpfn", "Ridge + TabPFN"), ("all five", "All five averaged")]
fig, ax = plt.subplots(2, 2, figsize=(12.5, 8), sharey=True, dpi=160)
for i, (nm, m) in enumerate((("2021-2024", d.season.between(2021, 2024)), ("2026, weeks 1-15", d.season == 2026))):
    for j, (k, t, ti) in enumerate((("spread", "margin", "Spreads"), ("total", "total", "Over/unders"))):
        a = ax[i, j]
        for y, (c, _) in enumerate(N):
            r0, r1 = (record(d, get(c, v, t), k, mask=m) for v in ("base", "both")); p0, p1 = r0["win"] * 100, r1["win"] * 100
            a.plot([p0, p1], [y, y], color="#b9c4d6", lw=2, zorder=2)
            a.plot(p0, y, "o", ms=8, mfc="white", mec="#191919", mew=1.6, zorder=3, label="Today" if y == 0 else None)
            a.plot(p1, y, "o", ms=8, color="#257de0", zorder=4, label="With both ideas" if y == 0 else None)
            a.text(58.4, y, f"{r0['w']}-{r0['l']}", va="center", fontsize=9, color="#666666"); a.text(62, y, f"{r1['w']}-{r1['l']}", va="center", fontsize=9, color="#191919", weight="bold")
        b = 98 / np.sqrt(r0["n"]); a.axvspan(50 - b, 50 + b, color="#ececec", zorder=0); a.axvline(52.38, color="#ec4647", lw=1.5, zorder=1)
        a.text(58.4, -0.75, "today", fontsize=8.5, color="#666666", va="center"); a.text(62, -0.75, "both ideas", fontsize=8.5, color="#191919", va="center")
        a.text(52.6, 6.72, "break-even 52.4%", color="#c4302f", fontsize=8.5, va="center")
        a.set_yticks(range(len(N)), [x for _, x in N], fontsize=10); a.set_xlim(41, 65.5); a.set_ylim(7.0, -1.1)
        a.set_xticks([42, 46, 50, 54, 58], [f"{x}%" for x in (42, 46, 50, 54, 58)]); a.tick_params(axis="y", length=0)
        a.set_title(f"{ti}, {nm} ({int(m.sum()):,} games)", loc="left", fontsize=11); a.spines[["top", "right", "left"]].set_visible(False)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=10)
fig.supxlabel("Win rate against the closing line. Grey band = what coin flipping gives 95% of the time.", fontsize=9, color="#666666")
plt.tight_layout(rect=(0, 0, 1, .96)); fig.savefig("/mnt/project-files/market-hawk/tweaks/ideas_winrate.png", facecolor="white")
