"""Forward sample: the frozen schemes on the live 2026 season (weeks 5+; 2025 is locked, so ratings carry from 2024).

    python scripts/experiments/form/forward_2026.py       # -> docs/results/experiments/form_forward_2026.json + preds

Frozen choices come from ``docs/results/experiments/form_schemes.json`` (tuned on 2014-2017 only). The stage-2 map is fit on
2012-2024. Predictions for every 2026 game with a final score go to ``data/processed/form_forward_2026_preds.parquet``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR, ROOT  # noqa: E402
from ratings import Obs, kalman_features, weighted_ratings  # noqa: E402

PROC = ROOT / "data" / "processed"
NAMED = {"S0 season to date": ("s0", 0.0), "S1 last 4 weeks": ("win", 4.0), "S2 half-life 4 weeks": ("exp", 4.0),
         "S2 half-life 16 weeks": ("exp", 16.0)}


def main():
    frozen = json.loads((OUTDIR / "form_schemes.json").read_text())
    obs = Obs(seasons=list(range(2011, 2025)) + [2026])
    g = obs.g[obs.g["game_type"] == "REG"][["game_id", "season", "week", "margin", "hs"]].copy()
    g = g[g["season"] >= 2012]
    g = g[~g.apply(lambda r: (r.season, r.week) in {(2020, 13), (2024, 17)}, axis=1)]
    done = g["margin"].notna()
    feats = {}
    for name, (scheme, param) in NAMED.items():
        omega, lam = frozen["chosen"][f"{scheme}:{param}"]
        feats[name] = weighted_ratings(obs, scheme, param, omega, lam, eval_seasons=list(range(2012, 2025)) + [2026])
    kf = kalman_features(obs, {c: np.array(list(frozen["kalman"][c]["params"].values())) for c in ("pass", "rush")})
    feats["S3 Kalman (estimated drift)"] = kf
    rows = []
    for name, f in feats.items():
        d = g.merge(f[["game_id", "f_pass", "f_rush"]], on="game_id")
        d["field"] = d["hs"]
        X = d[["field", "f_pass", "f_rush"]].to_numpy(float)
        tr = (d["season"] <= 2024).to_numpy() & np.isfinite(X).all(1) & d["margin"].notna().to_numpy()
        beta = np.linalg.lstsq(X[tr], d["margin"].to_numpy()[tr], rcond=None)[0]
        te = d["season"] == 2026
        rows.append(pd.DataFrame({"game_id": d["game_id"][te], "week": d["week"][te], "margin": d["margin"][te],
                                  "pred": X[te] @ beta, "scheme": name}))
    P = pd.concat(rows, ignore_index=True)
    P = P[P["margin"].notna()]
    P.to_parquet(PROC / "form_forward_2026_preds.parquet")
    from nfl_market.data.games import load_nflverse_lines

    ln = load_nflverse_lines()[["game_id", "spread_line"]]
    P = P.merge(ln, on="game_id", how="left")
    res = {"weeks": sorted(map(int, P["week"].unique())), "schemes": {}}
    for name, d in P.groupby("scheme"):
        for lab, m in (("weeks_5plus", d["week"] >= 5), ("all", d["week"] >= 1)):
            dd = d[m]
            e = dd["margin"] - dd["pred"]
            res["schemes"].setdefault(name, {})[lab] = {"n": int(len(dd)), "rmse": float(np.sqrt((e ** 2).mean())),
                                                        "mae": float(e.abs().mean())}
        dd = d[d["week"] >= 5]
        if dd["spread_line"].notna().all() and len(dd) > 30:
            res["schemes"][name]["close_rmse"] = float(np.sqrt(((dd["margin"] - dd["spread_line"]) ** 2).mean()))
    (OUTDIR / "form_forward_2026.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
