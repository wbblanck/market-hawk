"""Does the QB-quality-gap term add to ridge_v3?  (research only)

Per team-game, ``dq`` = the starter's quality minus the previous game's starter's quality (EPA per dropback over the
previous 16 games, shrunk with 200 pseudo-dropbacks, as-of that game; 0 when the starter did not change). The game
feature is ``dq_home - dq_away``. We regress ridge_v3's own error (margin - ridge_v3) on it, with the coefficient
fitted leave-one-season-out, and score the corrected prediction against the nflverse close.

CAVEAT: the starter is the QB with the most dropbacks in the game (nflverse), which is known only after the game
(in-game injuries can change it), so this is an optimistic upper bound for what a pre-kickoff version could earn.

    python scripts/experiments/form/qb_ridge_v3.py     # -> docs/results/experiments/form_qb_ridge_v3.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR, ROOT  # noqa: E402
from nfl_market.data.games import FRANCHISE_MAP, load_nflverse_lines  # noqa: E402
from ratings import Obs  # noqa: E402


def team_game_dq(obs):
    g = obs.g
    qb = pd.read_parquet(ROOT / "data" / "raw" / "nflverse_ext" / "qb_game.parquet")
    qb["team"] = qb["team"].replace(FRANCHISE_MAP)
    qb = qb.merge(g[["game_id", "kickoff"]], on="game_id").sort_values(["player_id", "kickoff"])

    def prior(d):
        ce = d["qb_epa"].shift(1).rolling(16, min_periods=1).sum()
        cd = d["dropbacks"].shift(1).rolling(16, min_periods=1).sum()
        return (ce / (cd + 200)).fillna(0)

    qb["prior"] = qb.groupby("player_id", group_keys=False).apply(prior, include_groups=False)
    st = qb.sort_values(["dropbacks", "player_id"], ascending=[False, True]).drop_duplicates(["game_id", "team"])
    rows = []
    for hc in ("hi", "ai"):
        rows.append(pd.DataFrame({"game_id": g["game_id"], "team": [obs.teams[i] for i in g[hc]], "season": g["season"],
                                  "k": g["kickoff"], "side": "home" if hc == "hi" else "away"}))
    d = pd.concat(rows).merge(st[["game_id", "team", "player_id", "prior"]], on=["game_id", "team"], how="left")
    d = d.sort_values(["team", "season", "k"])
    grp = d.groupby(["team", "season"])
    d["chg"] = grp["player_id"].shift(1).notna() & (d["player_id"] != grp["player_id"].shift(1))
    d["dq"] = np.where(d["chg"], d["prior"] - grp["prior"].shift(1), 0.0)
    d["dq"] = d["dq"].fillna(0.0)
    w = d.pivot(index="game_id", columns="side", values="dq")
    return (w["home"] - w["away"]).rename("x").reset_index(), d


def main():
    obs = Obs(seasons=list(range(2011, 2025)))
    x, d = team_game_dq(obs)
    o = pd.read_parquet(ROOT / "data" / "processed" / "step3_oof_predictions.parquet")
    o = o[o["model_id"] == "ridge_v3"][["game_id", "season", "week", "pred_margin"]]
    p = pd.read_parquet(ROOT / "data" / "processed" / "form_scheme_preds.parquet")
    p = p[p["scheme"] == "S0 season to date"][["game_id", "margin"]]
    lines = load_nflverse_lines()[["game_id", "spread_line"]].rename(columns={"spread_line": "close"})
    t = o.merge(p, on="game_id").merge(lines, on="game_id").merge(x, on="game_id")
    t = t[t["season"] >= 2018].copy()
    t["resid"] = t["margin"] - t["pred_margin"]
    res = {"n_games": int(len(t)), "n_games_with_qb_change": int((t["x"] != 0).sum()), "sd_x": float(t["x"].std())}

    m = sm.OLS(t["resid"], sm.add_constant(t["x"])).fit(cov_type="cluster",
                                                         cov_kwds={"groups": t["season"] * 100 + t["week"]})
    res["in_sample"] = {"slope_points_per_epa_gap": float(m.params["x"]), "se": float(m.bse["x"]),
                        "ci": [float(m.params["x"] - 1.96 * m.bse["x"]), float(m.params["x"] + 1.96 * m.bse["x"])]}

    t["new"] = np.nan
    for s in sorted(t["season"].unique()):
        tr = t[t["season"] != s]
        b = np.polyfit(tr["x"], tr["resid"], 1)
        te = t["season"] == s
        t.loc[te, "new"] = t.loc[te, "pred_margin"] + b[0] * t.loc[te, "x"] + b[1]

    def score(sub):
        f = lambda c: {"rmse": float(np.sqrt(((sub["margin"] - sub[c]) ** 2).mean())),
                       "mae": float((sub["margin"] - sub[c]).abs().mean())}
        return {"n": int(len(sub)), "close": f("close"), "ridge_v3": f("pred_margin"), "ridge_v3_plus_qb_gap": f("new")}

    res["leave_one_season_out"] = {"2018-24": score(t), "2021-24": score(t[t["season"] >= 2021])}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_qb_ridge_v3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
