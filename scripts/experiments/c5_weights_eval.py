"""Grade every 25%-step weighting of c5's four no-weather members, 2015-2024, against nflverse lines (close-like)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402

PARTS = ["ridge_v2", "xgb_v2", "xgb_v3_huber", "xgb_v3_shallow"]
d = pd.read_parquet(ROOT / "data/processed/c5_members_2015_2024.parquet")
g = load_games().merge(load_nflverse_lines(), on="game_id")
g = g[(g.season.between(2015, 2024)) & (g.game_type == "REG") & g.home_score.notna()].set_index("game_id")
W = {m: d[d.model_id == m].set_index("game_id").loc[g.index] for m in PARTS}
names = {tuple(k): "/".join(str(n * 25) for n in k) for k in itertools.product(range(5), repeat=4) if sum(k) == 4}
out = {"games": len(g), "weights_order": PARTS}
for market, col, line, actual in [("spread", "pred_margin", "spread_line", g.home_score - g.away_score),
                                  ("total", "pred_total", "total_line", g.home_score + g.away_score)]:
    res = np.sign(actual - g[line])
    hits = {}
    for k, nm in names.items():
        p = sum(W[m][col] * (n / 4) for m, n in zip(PARTS, k))
        pick = np.sign((p - g[line]).round(4))
        ok = (pick == res).astype(float)
        ok[(res == 0) | (pick == 0)] = np.nan
        hits[nm] = ok
    h = pd.DataFrame(hits)
    by = h.groupby(g.season).agg(["sum", "count"])
    tab = pd.DataFrame({"W": h.sum(), "L": h.count() - h.sum()})
    tab["pct"] = 100 * tab.W / (tab.W + tab.L)
    tab["seasons_above_524"] = [int((h[c].groupby(g.season).mean() > 0.524).sum()) for c in h]
    for a, b in [(2015, 2019), (2020, 2024)]:
        tab[f"pct_{a}_{b}"] = 100 * h[g.season.between(a, b)].mean()
    # choose the weighting on all earlier seasons only, then use it the next season
    chosen, wk = [], []
    for s in range(2018, 2025):
        best = h[g.season < s].mean().idxmax()
        chosen.append((s, best))
        wk.append(h.loc[g.season == s, best])
    wk = pd.concat(wk)
    eq = h.loc[wk.index, "25/25/25/25"]
    pred = pd.DataFrame({m: W[m][col] - g[line] for m in PARTS})
    out[market] = {
        "table": tab.round(2).to_dict("index"),
        "pick_weights_from_past_2018_2024": {"chosen": chosen, "pct": round(100 * wk.mean(), 2), "n": int(wk.count()),
                                             "equal_weights_pct": round(100 * eq.mean(), 2)},
        "pred_minus_line_corr": pred.corr().round(3).to_dict(),
        "pick_agreement_with_ridge": {m: round(float((np.sign(pred[m]) == np.sign(pred["ridge_v2"])).mean()), 3) for m in PARTS},
    }
    print(market)
    print(tab.sort_values("pct", ascending=False).iloc[np.r_[0:6, -4:0]].round(2).to_string())
    for n in ["100/0/0/0", "0/100/0/0", "0/0/100/0", "0/0/0/100", "25/25/25/25", "25/50/25/0"]:
        print(n, tab.loc[n].round(2).to_dict())
    print(out[market]["pick_weights_from_past_2018_2024"])
    print(pred.corr().round(2).to_string())
    print(out[market]["pick_agreement_with_ridge"])
json.dump(out, open(ROOT / "docs/results/experiments/c5_weights_history.json", "w"), indent=1)
print(len(g))
