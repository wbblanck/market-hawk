"""Chart: profit per bet (with 95% range) for the model combinations, totals and spreads, 2015-24 and 2021-24 (research only).

    python scripts/experiments/combos_chart.py [out.png]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import combos_vs_line as cl
import vs_closing_line_table as vt

NAMES = {"c1": "ridge_v3 + xgb_v3 + TabPFN", "c2": "xgb_v3 + TabPFN", "c3": "ridge_v3 + TabPFN",
         "c4": "3 xgb variants", "c5": "ridge_v3 + 3 xgb variants", "c6": "All five models",
         "ridge_v3": "ridge_v3 (current model)", "xgb_v3": "xgb_v3 alone", "blend_rx3": "ridge_v3 + xgb_v3 (earlier blend)"}
REFS = {"ridge_v3", "xgb_v3", "blend_rx3"}
BLUE, GREY, TEXT, MUTED = "#257de0", "#7a7a7a", "#191919", "#666666"


def rows_for(d, frm):
    x = d[d.season >= frm]
    t, _, _ = vt.block(x[x.model_id.isin(NAMES)])
    return t.set_index("model")


def panel(ax, t, order, kind, title):
    ax.axvspan(-14, 0, color="#fbeaea", alpha=0.6, lw=0)
    ax.axvline(0, color=MUTED, lw=1.2)
    for i, k in enumerate(order):
        y = len(order) - 1 - i
        r = t.loc[k]
        c = GREY if k in REFS else BLUE
        lo, hi, roi = r[f"{kind}_lo"], r[f"{kind}_hi"], r[f"{kind}_roi"]
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(roi, y, "o", color=c, ms=8, mec="white", mew=1.2, zorder=3)
        lab = f"{roi:+.1f}%" if abs(roi) >= 0.05 else "0.0%"
        ax.text(max(hi, 0) + 0.5, y, lab, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[k] for k in order[::-1]], fontsize=10, color=TEXT)
    for lbl, k in zip(ax.get_yticklabels(), order[::-1]):
        lbl.set_color(MUTED if k in REFS else TEXT)
    ax.set_xlim(-13, 10)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", lw=1); ax.set_axisbelow(True)
    ax.text(-12.7, -0.95, "loses money", fontsize=8.5, color="#b14242", va="center")
    ax.text(0.3, -0.95, "makes money", fontsize=8.5, color="#2b7a3d", va="center")
    ax.set_ylim(-1.3, len(order) - 0.4)


def main(out: str) -> None:
    d = vt.load()
    keep = {m for p in cl.COMBOS.values() for m in p} | set(REFS)
    d = cl.add_combos(d[d.model_id.isin(keep)])
    order = ["c1", "c2", "c3", "c4", "c5", "c6", "blend_rx3", "xgb_v3", "ridge_v3"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.4), dpi=200, sharey=True)
    for r_i, (kind, label) in enumerate((("total", "Over/under bets"), ("spread", "Point-spread bets"))):
        for c_i, frm in enumerate((2015, 2021)):
            n = d[d.season >= frm].game_id.nunique()
            t = rows_for(d, frm)
            ax = axs[r_i][c_i]
            panel(ax, t, order, kind, f"{label}, {frm}-2024 ({n:,} games)")
            if r_i == 1:
                ax.set_xlabel("Profit per $1 bet (%), 1 unit on the model's side of the line", fontsize=9, color=MUTED)
    fig.suptitle("Do any combinations of the best models make money betting against the closing line?",
                 x=0.01, ha="left", fontsize=12.5, color=TEXT)
    fig.text(0.01, 0.012, "Dot = result; line = 95% plausible range. Where a line crosses zero, the result could be luck either way.\n"
             "Grey = single models and the earlier blend, for reference. TabPFN is refit once a season. Paper results at nflverse lines.",
             fontsize=8.5, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/market-hawk/reports/combos_profit_chart.png")
