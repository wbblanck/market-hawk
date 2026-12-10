"""Pre-registered follow-up to the TabPFN test (20261202-tabpfn-01, section B): does a TabPFN pass hold beyond the line?

Runs the slope and hit-rate tests of section A on the saved out-of-fold predictions
(``docs/results/experiments/hf_ci/tabpfn_oof_predictions.parquet``), per target, TabPFN against the all-history ridge_v3
reference, with the nflverse line as the close-like benchmark. 2025 is never read.

    python scripts/experiments/tabpfn_beyond_line.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from qb_hier_backtest import SEED, clustered_slopes, slope  # noqa: E402

from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402
from nfl_market.models.runner import attach_outcomes  # noqa: E402

PRED = ROOT / "docs" / "results" / "experiments" / "hf_ci" / "tabpfn_oof_predictions.parquet"
OUT = ROOT / "docs" / "results" / "experiments" / "tabpfn_beyond_line.md"
CAND, REF, B = "tabpfn_v2", "ridge_v3_full_history", 10_000


def main():
    preds = pd.read_parquet(PRED)
    assert preds["season"].max() <= 2024
    games = load_games()
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    df = attach_outcomes(preds, games).merge(lines, on="game_id")
    g = games.set_index("game_id")
    rows = []
    for target, pcol, line, res in (("margin", "pred_margin", "spread_line", "margin"),
                                    ("total", "pred_total", "total_line", "total")):
        w = df.pivot(index="game_id", columns="model_id", values=pcol)[[CAND, REF]]
        w = w.join(df.drop_duplicates("game_id").set_index("game_id")[[line, res]]).dropna()
        w["season"], w["week"] = g.loc[w.index, "season"], g.loc[w.index, "week"]
        w["y"] = w[res] - w[line]
        for m in (CAND, REF):
            w[f"x_{m}"] = w[m] - w[line]
        bs = clustered_slopes(w, [CAND, REF], B, SEED)
        r = {"target": target, "n": len(w)}
        for m in (CAND, REF):
            x, y = w[f"x_{m}"].to_numpy(), w["y"].to_numpy()
            pick = (np.abs(x) >= 1.5) & (y != 0)
            hit = np.sign(x) == np.sign(y)
            k, n = int(hit[pick].sum()), int(pick.sum())
            tag = "tabpfn" if m == CAND else "ridge"
            r.update({f"slope_{tag}": slope(x, y), f"slope_{tag}_lo95": float(np.quantile(bs[m], 0.05)),
                      f"p1_{tag}": float(np.mean(bs[m] <= 0)), f"picks_{tag}": n, f"hit_{tag}": k / n if n else np.nan,
                      f"p2_{tag}": float(binomtest(k, n, 0.5238, alternative="greater").pvalue) if n else 1.0})
            for name, mask in (("2015_2019", w.season <= 2019), ("2020_2024", w.season >= 2020)):
                d = w[mask]
                r[f"slope_{tag}_{name}"] = slope(d[f"x_{m}"].to_numpy(), d["y"].to_numpy())
        r["diff_slope_lo95"] = float(np.quantile(bs[CAND] - bs[REF], 0.05))
        r["pass"] = bool(r["p1_tabpfn"] <= 0.05 and r["p2_tabpfn"] <= 0.05 and r["slope_tabpfn"] > r["slope_ridge"]
                         and r["slope_tabpfn_2015_2019"] > 0 and r["slope_tabpfn_2020_2024"] > 0)
        rows.append(r)
    t = pd.DataFrame(rows)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    L = ["# TabPFN beyond-the-line follow-up", "",
         "Pre-registered follow-up (section B of preregistration_hf_review.md): the section A slope and hit-rate tests on the "
         "TabPFN out-of-fold predictions, against the all-history ridge_v3 reference. Line = nflverse spread_line / total_line. "
         "One-sided 95% bounds, season-week cluster bootstrap, 10,000 draws. 2025 not read.", "",
         "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    L += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)]
    OUT.write_text("\n".join(L) + "\n")
    print(t.T.to_string())


if __name__ == "__main__":
    main()
