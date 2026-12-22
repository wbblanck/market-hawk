import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
P = pd.read_parquet(ROOT / "data/processed/tweak_preds.parquet")
for c in P.columns:
    if "__" in c: d[c] = P[c].to_numpy()
for t in ("margin", "total"):
    d[f"blend_oa__{t}"] = (d[f"oa__{t}"] + d[f"xgb_huber_oa__{t}"]) / 2
NAMES = [("ridge_v3", "Current picks model (ridge_v3)"), ("oa", "+ opponent-adjusted EPA"),
         ("mkt", "+ ratings from past betting lines"), ("oa_mkt", "+ both of the above"),
         ("blend_oa", "Blend: ridge + XGBoost, both with EPA adjustment"), ("xgb_v3_huber", "XGBoost (huber) as rebuilt here"),
         ("win10", "Train on last 10 seasons only"), ("wins", "Clip blowout scores in training")]
tm = d.season.between(2015, 2024)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, dpi=160)
INK, MUTE, BLUE, BASE = "#191919", "#666666", "#257de0", "#191919"
for ax, (kind, tgt, title) in zip(axes, (("spread", "margin", "Spreads"), ("total", "total", "Over/unders"))):
    rows = []
    for k, nm in NAMES:
        r = record(d, d[f"{k}__{tgt}"], kind, mask=tm)
        n = r["w"] + r["l"]; p = r["win"]; se = np.sqrt(p * (1 - p) / n)
        rows.append((nm, p * 100, 1.96 * se * 100, r["w"], r["l"], k))
    n_all = rows and (rows[0][3] + rows[0][4])
    band = 1.96 * np.sqrt(.25 / n_all) * 100
    ax.axvspan(50 - band, 50 + band, color="#e9e9e9", zorder=0)
    ax.axvline(52.38, color="#ec4647", lw=1.5, zorder=1)
    ax.text(52.5, -0.75, "break-even 52.4%", color="#ec4647", fontsize=8.5, va="center")
    for i, (nm, p, e, w, l, k) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.errorbar(p, y, xerr=e, fmt="o", color=BASE if k == "ridge_v3" else BLUE, ms=7, lw=1.5, capsize=0, zorder=3)
        ax.text(57.6, y, f"{w}-{l}  {p:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5, color=INK)
    ax.set_xlim(45, 60); ax.set_ylim(-1.2, len(rows) - 0.4)
    ax.set_title(title + " vs the closing line, 2015-2024", fontsize=11, color=INK, loc="left")
    ax.set_xlabel("Win rate (dots) with 95% range; grey band = what a coin flip gives", fontsize=8.5, color=MUTE)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(colors=MUTE, labelsize=8.5)
    ax.set_xticks([46, 48, 50, 52, 54]); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
fig.suptitle("None of the tweaks moves win rate out of coin-flip territory (2,743 games, 1 unit at -110, no minimum edge)", fontsize=11.5, color=INK, x=0.01, ha="left")
plt.tight_layout(rect=(0, 0, 1, 0.95))
out = "/mnt/project-files/market-hawk/tweaks/tweak_winrate_2015_2024.png"
fig.savefig(out, facecolor="white"); print(out)
