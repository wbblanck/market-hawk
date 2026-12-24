"""Grade every model's 2020-2024 picks against the opening line (descriptive, research only, 2026-12-24).

Inputs: ``data/processed/open_oof_*.parquet`` (open_line_oof.py), ``tabpfn_weekly_*.parquet`` (tabpfn_weekly_run.py; 2021-2024
copies sit in docs/results/experiments/tabpfn_weekly), ``tft_preds.parquet`` (tweaks/tft.py) and the local-only opening
lines ``data/raw/asb_lines.parquet`` (asb_lines.py; bet365 "open" = first price recorded). Only aggregates are written.

Regular season only, the same games for every model. Pick = the model's side of the line, pushes dropped. 2025 and 2026
are never read.

    python scripts/experiments/open_line_grade.py   # -> docs/results/experiments/open_line_grade_2020_2024.{md,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import asb_lines
from by_year_table import BL, COMBOS, COMBOS_W

from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.holdout import is_holdout

SEASONS = list(range(2020, 2025))
BREAK_EVEN = 110 / 210
P = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "results" / "experiments" / "open_line_grade_2020_2024"
# ryanpmcintire/nfl_py3, Gaussian opener run 20260905, its own per-season table (docs/opener_evaluation.md): spreads only,
# graded on its Tuesday 9:00 ET cross-book median. 2020-24 = their 802-701 total less 2025's 138-129.
THEIRS = {"2020-24": (664, 572), "2021-24": (549, 467)}
CHART = {"ridge_v3": "Ridge (picks model)", "blend_rx3": "Ridge + XGBoost blend", "tabpfn_v2_wk": "TabPFN, weekly",
         "tft_v1": "TFT", "lgbm": "LightGBM", "xgb_v3_huber_35": "XGBoost huber", "ridge_v2@wed": "Ridge, cut at Wednesday"}


def predictions() -> dict[str, pd.DataFrame]:
    frames = [pd.read_parquet(f) for f in sorted(P.glob("open_oof_*.parquet"))]
    frames += [pd.read_parquet(f) for f in sorted(P.glob("tabpfn_weekly_20*.parquet"))]
    frames.append(pd.read_parquet(P / "tft_preds.parquet").rename(columns={"tft__margin": "pred_margin",
                                                                          "tft__total": "pred_total"}).assign(model_id="tft_v1"))
    p = pd.concat(frames, ignore_index=True)[["game_id", "model_id", "pred_margin", "pred_total"]]
    w = {m: x.drop_duplicates("game_id").set_index("game_id")[["pred_margin", "pred_total"]] for m, x in p.groupby("model_id")}
    for name, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        if all(k in w for k in parts):
            idx = w[parts[0]].index
            for k in parts[1:]:
                idx = idx.intersection(w[k].index)
            w[name] = sum(w[k].loc[idx] for k in parts) / len(parts)
    return w


def game_table() -> pd.DataFrame:
    g = load_games()
    g = g[g.season.isin(SEASONS) & g.home_score.notna() & g.game_type.eq("REG")]
    assert not is_holdout(g["game_id"]).any()
    lines = asb_lines.load()[["game_id", "home_line_open", "total_open"]]
    close = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    d = g[["game_id", "season", "home_score", "away_score"]].merge(lines, on="game_id").merge(close, on="game_id")
    d = d.dropna(subset=["home_line_open", "total_open", "spread_line", "total_line"])
    d["margin"], d["total"] = d.home_score - d.away_score, d.home_score + d.away_score
    d["open_margin"] = -d.home_line_open      # expected home margin, same sign as spread_line
    return d.set_index("game_id")


def graded(d: pd.DataFrame, pred: pd.Series, line: str, actual: str) -> pd.Series:
    """True = win, False = loss, per game; pushes and no-pick games dropped."""
    edge, res = pred.reindex(d.index) - d[line], d[actual] - d[line]
    keep = edge.notna() & edge.ne(0) & res.ne(0)
    return (np.sign(edge[keep]) == np.sign(res[keep]))


def record(won: pd.Series) -> tuple[int, int, float, float]:
    w, l = int(won.sum()), int((~won).sum())
    if not w + l:
        return w, l, np.nan, np.nan
    return w, l, 100 * w / (w + l), 100 * beta.sf(BREAK_EVEN, w + 1, l + 1)


def chart(t: pd.DataFrame, n: int) -> None:
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, facecolor="#fcfcfb")
    half = 1.96 * 50 / np.sqrt(n)
    for ax, kind, title in zip(axes, ("spread", "total"), ("Spreads", "Over/unders"), strict=True):
        rows = [(label, *t.loc[m, [f"{kind}_w", f"{kind}_l", f"{kind}_pct"]]) for m, label in CHART.items() if m in t.index]
        if kind == "spread":
            w, l = THEIRS["2020-24"]
            rows.append(("nfl_py3 (their Tuesday line)", w, l, 100 * w / (w + l)))
        else:
            rows.append(("nfl_py3 (their Tuesday line)", np.nan, np.nan, np.nan))  # shared y labels
        ax.set_facecolor("#fcfcfb")
        ax.axvspan(50 - half, 50 + half, color="#efeee9", zorder=0)
        ax.axvline(100 * BREAK_EVEN, color=ink, lw=1, ls="--", zorder=1)
        for y, (label, w, l, pct) in enumerate(rows):
            if not np.isfinite(pct):
                continue
            ax.plot(pct, y, "o", ms=9, color="#8a8984" if label.startswith("nfl_py3") else "#2a78d6", zorder=3)
            ax.annotate(f"{pct:.1f}%  {int(w)}-{int(l)}", (pct, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=ink, bbox={"fc": "#fcfcfb", "ec": "none", "pad": 1})
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=ink, fontsize=9)
        ax.set_xlim(46, 60)
        ax.set_title(title, loc="left", color=ink, fontsize=11)
        ax.tick_params(colors=muted, length=0)
        ax.grid(axis="y", color=grid, lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("picks that won, %", color=muted, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("2020-2024 picks against the opening line", x=0.01, ha="left", color=ink, fontsize=13)
    fig.text(0.01, 0.01, "Dashed line = 52.4% break-even at -110. Shaded = where a coin flip usually lands. Opening line = bet365 "
             "first price (AusSportsBetting); pushes dropped.", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT.with_suffix(".png"), dpi=160)


def main() -> None:
    d, preds = game_table(), predictions()
    # one common set of games for every model
    for w in preds.values():
        d = d[d.index.isin(w.dropna(subset=["pred_margin"]).index)]
    rows, by_season = {}, {}
    for m, w in preds.items():
        row = {}
        for kind, line, actual, col in (("spread", "open_margin", "margin", "pred_margin"),
                                        ("total", "total_open", "total", "pred_total")):
            if m == "kalman_gs_v1" and kind == "total":
                continue
            won = graded(d, w[col], line, actual)
            if won.empty:
                continue
            row.update(zip([f"{kind}_w", f"{kind}_l", f"{kind}_pct", f"{kind}_above"], record(won), strict=True))
            later = won[d.season.reindex(won.index) >= 2021]
            row.update({f"{kind}_w21": int(later.sum()), f"{kind}_l21": int((~later).sum())})
            close = graded(d, w[col], "spread_line" if kind == "spread" else "total_line", actual)
            row[f"{kind}_close"] = record(close)[2]
            if kind == "spread":
                by_season[m] = {s: record(won[d.season.reindex(won.index) == s])[2] for s in SEASONS}
        rows[m] = row
    t = pd.DataFrame.from_dict(rows, orient="index").sort_values("spread_pct", ascending=False)

    move = (d.spread_line - d.open_margin).abs()
    md = [(f"# Every model against the opening spread and total, 2020-2024\n\nRegular season, the same {len(d):,} games for every "
          f"model ({', '.join(f'{s}: {n}' for s, n in d.groupby('season').size().items())}). Opening line = bet365's first "
          "recorded price (AusSportsBetting, personal use, kept local). Closing line = nflverse (close-like). The closing "
          f"spread differs from the opening one by {move.mean():.2f} points on average and in {100 * move.gt(0).mean():.0f}% of "
          "games. Models predict 24 hours before kickoff, after the opening line was posted, so these are not bets anyone "
          "could have placed; `@wed` rows are cut at Wednesday noon ET. TabPFN weekly, TFT and LightGBM test rows use "
          "recorded weather; the other weather models use archived forecasts. 'Above break-even' is the chance the true win "
          "rate is over 52.4%, taking the record alone; with this many models tried, the top row is flattered.\n\n"
          f"nfl_py3 on its own Tuesday line (spreads): 2020-24 {THEIRS['2020-24'][0]}-{THEIRS['2020-24'][1]} "
          f"({100 * THEIRS['2020-24'][0] / sum(THEIRS['2020-24']):.1f}%), 2021-24 {THEIRS['2021-24'][0]}-{THEIRS['2021-24'][1]} "
          f"({100 * THEIRS['2021-24'][0] / sum(THEIRS['2021-24']):.1f}%). A different line and game set, so compare loosely.\n")]
    for kind, title in (("spread", "Spreads"), ("total", "Over/unders")):
        x = t.dropna(subset=[f"{kind}_pct"]).sort_values(f"{kind}_pct", ascending=False)
        md.append(f"\n## {title}\n\n| model | 2020-24 vs open | win % | above break-even | 2021-24 vs open | win % | 2020-24 vs close, win % |\n"
                  "|---|---|---|---|---|---|---|\n")
        for m, r in x.iterrows():
            w, l, w2, l2 = (int(r[f"{kind}_{k}"]) for k in ("w", "l", "w21", "l21"))
            md.append(f"| {m} | {w}-{l} | {r[f'{kind}_pct']:.1f} | {r[f'{kind}_above']:.0f}% | {w2}-{l2} | "
                      f"{100 * w2 / (w2 + l2):.1f} | {r[f'{kind}_close']:.1f} |\n")
    md.append("\n## Spreads vs open by season, win %\n\n| model | " + " | ".join(map(str, SEASONS)) + " |\n|---|" + "---|" * len(SEASONS) + "\n")
    for m in t.index:
        md.append(f"| {m} | " + " | ".join(f"{by_season[m][s]:.1f}" for s in SEASONS) + " |\n")
    OUT.with_suffix(".md").write_text("".join(md))
    chart(t, int(t.spread_w.iloc[0] + t.spread_l.iloc[0]))
    print(len(d), d.groupby("season").size().to_dict(), f"open-close {move.mean():.2f}")
    print(t[["spread_w", "spread_l", "spread_pct", "spread_above", "spread_w21", "spread_l21", "spread_close", "total_w",
             "total_l", "total_pct", "total_above"]].round(1).to_string())


if __name__ == "__main__":
    main()
