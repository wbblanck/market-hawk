"""Equal-weight combinations of the best models against ridge_v3, blend_rx3 and the closing line (20261210-combos-01).

    python scripts/experiments/combos_vs_line.py [from_season]   # -> docs/results/combos_vs_line.md (2015) or combos_vs_line_<from>_2024.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import vs_closing_line_table as vt

FROM = int(sys.argv[1]) if len(sys.argv) > 1 else 2015
OUT = ROOT / "docs" / "results" / ("combos_vs_line.md" if FROM == 2015 else f"combos_vs_line_{FROM}_2024.md")
COMBOS = {
    "c1": ("ridge_v3", "xgb_v3", "tabpfn_v2"),
    "c2": ("xgb_v3", "tabpfn_v2"),
    "c3": ("ridge_v3", "tabpfn_v2"),
    "c4": ("xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
    "c5": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
    "c6": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2"),
}
SHOW = ["ridge_v3", "xgb_v3", "blend_rx3", "tabpfn_v2"] + list(COMBOS)


def add_combos(d: pd.DataFrame) -> pd.DataFrame:
    base = d[["game_id", "season", "week", "home_score", "away_score", "spread_line", "total_line", "home_spread_odds",
              "away_spread_odds", "over_odds", "under_odds", "margin", "total"]].drop_duplicates("game_id").set_index("game_id")
    out = []
    for name, parts in COMBOS.items():
        sub = [d[d.model_id == p].set_index("game_id")[["pred_total", "pred_margin"]] for p in parts]
        avg = sum(sub) / len(sub)
        x = base.join(avg, how="inner").dropna(subset=["pred_total"]).reset_index()
        x["model_id"] = name
        out.append(x)
    return pd.concat([d] + out, ignore_index=True)


def paired(d: pd.DataFrame, cand: str, ref: str, col: str, y: str, B=2000, seed=0):
    a = d[d.model_id == cand].set_index("game_id"); b = d[d.model_id == ref].set_index("game_id")
    idx = a.index.intersection(b.index)
    x = ((a.loc[idx, col] - a.loc[idx, y]).abs() - (b.loc[idx, col] - b.loc[idx, y]).abs())
    cl = (a.loc[idx, "season"].astype(str) + "-" + a.loc[idx, "week"].astype(str)).to_numpy()
    u, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, weights=x.to_numpy()); n = np.bincount(inv)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(u), (B, len(u)))
    r = s[i].sum(1) / n[i].sum(1)
    seasons = a.loc[idx, "season"].to_numpy()
    better = sum(x.to_numpy()[seasons == s_].mean() < 0 for s_ in np.unique(seasons))
    return x.mean(), np.percentile(r, [2.5, 97.5]), np.percentile(r, [0.5, 99.5]), better, len(np.unique(seasons))


def main() -> None:
    d = vt.load()
    d = d[d.season >= FROM]
    keep = {m for p in COMBOS.values() for m in p} | {"ridge_v3", "xgb_v3", "blend_rx3", "tabpfn_v2"}
    d = d[d.model_id.isin(keep)]
    d = add_combos(d)
    rows, lm_t, lm_s = vt.block(d[d.model_id.isin(SHOW)])
    rows = rows.set_index("model").loc[SHOW].reset_index()
    tests = []
    for c in COMBOS:
        for ref in ("ridge_v3", "blend_rx3"):
            dt, ci95, ci99, better, ns = paired(d, c, ref, "pred_total", "total")
            dm, *_ = paired(d, c, ref, "pred_margin", "margin")
            tests.append(dict(candidate=c, vs=ref, total_diff=dt, lo95=ci95[0], hi95=ci95[1], lo99=ci99[0], hi99=ci99[1],
                              seasons_better=f"{better}/{ns}", margin_diff=dm))
    T = pd.DataFrame(tests)
    print(rows.round(2).to_string(index=False)); print(T.round(3).to_string(index=False))
    md = ["# Combinations of the best models against the closing line\n",
          "Experiment `20261210-combos-01` (list and rule frozen in `docs/methodology/experiment_log.md` before scoring). "
          f"Equal-weight means of the best single models, {FROM}-2024, {d.game_id.nunique():,} games"
          + ("." if FROM == 2015 else " (re-slice requested after the 2015-2024 results were seen, so descriptive only).")
          + " TabPFN v2 is fit once per season, not weekly (PR 25). The components were chosen because they scored well on "
          "these games, so every combination is optimistic. "
          "Bet = the combination's side of the nflverse closing total or spread, 1 unit at the closing price; 52.4% breaks even.\n",
          "Components: " + "; ".join(f"{k} = {' + '.join(v)}" for k, v in COMBOS.items()) + "\n",
          vt.md(rows, lm_t, lm_s),
          "\n## Paired difference in total miss (candidate minus reference; negative = candidate closer)\n",
          "| candidate | reference | total miss diff | 95% range | 99% range | seasons better | margin miss diff |\n|---|---|---|---|---|---|---|\n"]
    for _, r in T.iterrows():
        md.append(f"| {r.candidate} | {r.vs} | {r.total_diff:+.3f} | {r.lo95:+.3f} to {r.hi95:+.3f} | {r.lo99:+.3f} to {r.hi99:+.3f} | {r.seasons_better} | {r.margin_diff:+.3f} |\n")
    OUT.write_text("".join(md))


if __name__ == "__main__":
    main()
