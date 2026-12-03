"""Win/loss counts, exact 95% intervals and -110 ROI for the picks in the Hugging Face review tests.

Descriptive companion to the pre-registered P2 tests (hit rate vs the 52.38% break-even on games with
|prediction - line| >= 1.5, pushes dropped). Reads only saved model outputs; 2025 is never read.

    python scripts/experiments/hit_rate_counts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402
from nfl_market.models.runner import attach_outcomes  # noqa: E402

EXP = ROOT / "docs" / "results" / "experiments"
BE = 0.5238


def row(label: str, target: str, k: int, n: int) -> dict:
    lo, hi = (beta.ppf(.025, k, n - k + 1) if k else 0.0), (beta.ppf(.975, k + 1, n - k) if k < n else 1.0)
    return {"model": label, "target": target, "bets": n, "wins": k, "losses": n - k, "hit_rate": k / n,
            "ci95_exact": f"[{lo:.3f}, {hi:.3f}]", "p_vs_break_even": binomtest(k, n, BE, alternative="greater").pvalue,
            "roi_at_-110": (k / n) * (100 / 110) - (1 - k / n)}


def from_predictions(path: Path, models: list[str]) -> list[dict]:
    preds = pd.read_parquet(path)
    assert preds["season"].max() <= 2024
    df = attach_outcomes(preds, load_games()).merge(load_nflverse_lines()[["game_id", "spread_line", "total_line"]], on="game_id")
    out = []
    for target, pcol, line in (("margin", "pred_margin", "spread_line"), ("total", "pred_total", "total_line")):
        w = df.pivot(index="game_id", columns="model_id", values=pcol)[models]
        meta = df.drop_duplicates("game_id").set_index("game_id")[[line, target]]
        w = w.join(meta).dropna()
        y = (w[target] - w[line]).to_numpy()
        for m in models:
            x = (w[m] - w[line]).to_numpy()
            pick = (np.abs(x) >= 1.5) & (y != 0)
            out.append(row(m, target, int((np.sign(x) == np.sign(y))[pick].sum()), int(pick.sum())))
    return out


def main():
    rows = []
    for r in json.loads((EXP / "qb_hier_backtest.json").read_text())["results"]:
        rows.append(row("ridge_v3_qbh (QB test)", r["target"], round(r["hit_rate"] * r["picks_n"]), r["picks_n"]))
    rows += from_predictions(EXP / "hf_ci" / "tabpfn_oof_predictions.parquet", ["tabpfn_v2", "ridge_v3_full_history"])
    rows += from_predictions(EXP / "hf_ci" / "tabpfn_stack_predictions.parquet", ["tabpfn_stack", "tabpfn_resid"])
    t = pd.DataFrame(rows)
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    L = ["# Pick counts for the Hugging Face review tests", "",
         "Wins, losses, exact (Clopper-Pearson) 95% interval, one-sided exact binomial p-value against the 52.38% "
         "break-even, and ROI at -110 for picks with |prediction - line| >= 1.5 (pushes dropped), 2015-2024. Line = nflverse "
         "spread_line / total_line. Descriptive; the pre-registered decisions are in the per-test files.", "",
         "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    L += ["| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (EXP / "hit_rate_counts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
