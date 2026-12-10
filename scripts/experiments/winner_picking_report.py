"""Charts and markdown for the winner-picking test (reads docs/results/winner_picking.csv from winner_picking.py).

    python scripts/experiments/winner_picking_report.py   # -> docs/results/winner_picking.md and three PNGs
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
import winner_picking as wp

OUT = ROOT / "docs" / "results"
CHARTS = Path("/mnt/project-files/market-hawk/reports")
BLUE, GREY, RED, INK = "#2a6fb0", "#8a8f98", "#c2452d", "#222222"
PER = {"p2124": "2021-24 pooled (1,139 games)", "y2026": "2026 weeks 1-13 (193 games)"}
BASE = ["favorite (spread)", "favorite (moneyline)", "always home"]


def breakeven(d, W, R):
    """Mean break-even win % (1/(1+payout)) of the model's picks where it disagrees with the favorite."""
    out = {}
    for per in PER:
        sel = d[d.season <= 2024] if per == "p2124" else d[d.season == 2026]
        for m, pm in W.items():
            x = wp.picks(sel, pm)
            dis = x[x.disagree & ~x.tie]
            ml = np.where(dis.pick_home, dis.home_moneyline, dis.away_moneyline)
            out[(m, per)] = 100 * np.mean(1 / (1 + wp.dec_payout(ml))) if len(dis) else np.nan
    return out


def dot_chart(R, col, lo, hi, xlabel, title, fname, ref=None, ref_label=None, band=None, fmt="{:.1f}", sub=""):
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.5), sharey=False)
    for ax, per in zip(axes, PER):
        r = R[(R.period == per) & ~R.model.isin(BASE)].sort_values(col, ascending=True)
        y = np.arange(len(r))
        if band is not None:
            n = int(r.games.iloc[0]); half = 1.96 * np.sqrt(.25 / n) * 100
            ax.axvspan(50 - half, 50 + half, color="#e3e5e8", zorder=0, label=f"coin-flip band (50% ± {half:.1f})")
        ax.hlines(y, r[lo], r[hi], color=BLUE, lw=1.6, alpha=.55, zorder=2)
        ax.scatter(r[col], y, color=BLUE, s=34, zorder=3)
        if ref is not None:
            rv = R[(R.period == per) & (R.model == ref)][col].iloc[0]
            ax.axvline(rv, color=RED, ls="--", lw=1.6, zorder=1, label=f"{ref_label}: {fmt.format(rv)}")
        elif ref is None and col != "su_pct":
            ax.axvline(0, color=INK, lw=1, zorder=1, label="break-even (0%)")
        for yy, v in zip(y, r[col]):
            ax.text(v, yy + .32, fmt.format(v), ha="center", fontsize=7, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(r.model, fontsize=8.5)
        ax.set_title(PER[per] + sub, fontsize=11, loc="left"); ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#eceef0"); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(CHARTS / fname, dpi=130); plt.close(fig)


def main() -> None:
    R = pd.read_csv(OUT / "winner_picking.csv")
    d = wp.games_frame(); W, _ = wp.load_pred_margins()
    W["favorite (spread)"] = d.set_index("game_id").spread_line
    W["favorite (moneyline)"] = d.set_index("game_id").apply(lambda r: 1.0 if r.ml_fav_home else -1.0, axis=1)
    W["always home"] = pd.Series(1.0, index=d.game_id)
    be = breakeven(d, W, R)
    R["be_dis"] = [be[(m, p)] for m, p in zip(R.model, R.period)]
    R.to_csv(OUT / "winner_picking.csv", index=False)
    dot_chart(R, "su_pct", "su_lo", "su_hi", "Games won outright, % of games picked (dot = result, line = 95% range)",
              "Picking the winner: every model vs always picking the favorite", "winner_su_chart.png",
              ref="favorite (spread)", ref_label="always pick favorite", band=True)
    dot_chart(R, "roi_all", "roi_all_lo", "roi_all_hi", "Moneyline profit per 1-unit bet, % (dot = result, line = 95% range)",
              "1 unit on every pick at the moneyline: return on money bet", "winner_roi_all_chart.png",
              ref="favorite (spread)", ref_label="always bet favorite", fmt="{:+.1f}")
    dd = R[R.n_dis >= 10]
    dot_chart(dd, "roi_dis", "roi_dis_lo", "roi_dis_hi", "Moneyline profit per 1-unit bet, % (dot = result, line = 95% range)",
              "Only the games where the model picks the underdog (disagrees with the market favorite)", "winner_roi_disagree_chart.png",
              fmt="{:+.1f}", sub=" - bets on the ~170-200 (2026: ~35-50) games where the pick is the underdog")
    # ---- markdown tables
    def table(per):
        r = R[(R.period == per)].copy().sort_values("su_pct", ascending=False)
        s = "| model | right-wrong | win % (95% range) | vs favorite | all-picks ROI | picks vs favorite | won of those | break-even | ROI on those (95% range) |\n|---|---|---|---|---|---|---|---|---|\n"
        fav = R[(R.period == per) & (R.model == "favorite (spread)")].su_pct.iloc[0]
        for _, x in r.iterrows():
            dis = f"{int(x.dis_w)}-{int(x.dis_l)}" if x.n_dis else "-"
            dr = f"{x.roi_dis:+.1f}% ({x.roi_dis_lo:+.0f} to {x.roi_dis_hi:+.0f})" if x.n_dis >= 10 else ("-" if not x.n_dis else f"{x.roi_dis:+.1f}% (too few)")
            nm = f"**{x.model}**" if x.model in BASE else x.model
            s += (f"| {nm} | {int(x.correct)}-{int(x.wrong)} | {x.su_pct:.1f} ({x.su_lo:.1f} to {x.su_hi:.1f}) | {x.su_pct - fav:+.1f} | {x.roi_all:+.1f}% "
                  f"| {int(x.n_dis)} | {dis} ({x.dis_pct:.0f}%) | {x.be_dis:.0f}% | {dr} |\n" if x.n_dis else
                  f"| {nm} | {int(x.correct)}-{int(x.wrong)} | {x.su_pct:.1f} ({x.su_lo:.1f} to {x.su_hi:.1f}) | {x.su_pct - fav:+.1f} | {x.roi_all:+.1f}% | 0 | - | - | - |\n")
        return s
    (OUT / "winner_picking_tables.md").write_text("## 2021-24 pooled\n\n" + table("p2124") + "\n## 2026 weeks 1-13\n\n" + table("y2026"))
    print((OUT / "winner_picking_tables.md").read_text())


if __name__ == "__main__":
    main()
