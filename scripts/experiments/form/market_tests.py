"""Analysis C: do the rating schemes (and the form gap) carry information beyond the market?

    python scripts/experiments/form/market_tests.py            # -> docs/results/experiments/form_market.json

Closing line: nflverse ``spread_line`` (home expected margin, capture time unknown). Opening line: AusSportsBetting
(``data/raw/asb_lines.parquet``, Pinnacle to Feb 2018, bet365 after; personal use, never committed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR, ROOT  # noqa: E402
from nfl_market.data.games import load_nflverse_lines  # noqa: E402

PROC = ROOT / "data" / "processed"
TEST = list(range(2018, 2025))
RIDGE_OOF = PROC / "step3_oof_predictions.parquet"


def ols_cluster(y, X, cl):
    """OLS with an intercept and cluster-robust (CR1) standard errors; returns coef, se, n."""
    X = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    codes = pd.factorize(cl)[0]
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(codes):
        s = X[codes == c].T @ u[codes == c]
        meat += np.outer(s, s)
    G, n, k = len(np.unique(codes)), len(y), X.shape[1]
    V = XtXi @ meat @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta, np.sqrt(np.diag(V))


def fmt(beta, se, names):
    return {n: {"coef": float(b), "se": float(s), "ci": [float(b - 1.96 * s), float(b + 1.96 * s)]}
            for n, b, s in zip(names, beta, se)}


def wf_ols(df, ycol, xcols, seasons, first_train=2014):
    """Walk-forward fit (all earlier seasons >= first_train), return predicted y for ``seasons``."""
    out = []
    for s in seasons:
        tr = df[(df["season"] < s) & (df["season"] >= first_train)].dropna(subset=[ycol, *xcols])
        te = df[df["season"] == s].dropna(subset=xcols)
        X = np.column_stack([np.ones(len(tr)), tr[xcols].to_numpy(float)])
        beta = np.linalg.lstsq(X, tr[ycol].to_numpy(float), rcond=None)[0]
        out.append(pd.Series(np.column_stack([np.ones(len(te)), te[xcols].to_numpy(float)]) @ beta, index=te.index))
    return pd.concat(out)


def main():
    preds = pd.read_parquet(PROC / "form_scheme_preds.parquet")
    wide = preds.pivot_table(index="game_id", columns="scheme", values="pred")
    base = preds.drop_duplicates("game_id")[["game_id", "season", "week", "margin"]].set_index("game_id")
    d = base.join(wide)
    lines = load_nflverse_lines()[["game_id", "spread_line"]].rename(columns={"spread_line": "close"})
    asb = pd.read_parquet(ROOT / "data" / "raw" / "asb_lines.parquet")
    asb = asb.assign(open=-asb["home_line_open"])[["game_id", "open"]]
    d = d.join(lines.set_index("game_id")).join(asb.set_index("game_id"))
    if RIDGE_OOF.exists():
        o = pd.read_parquet(RIDGE_OOF)
        o = o[o["model_id"] == "ridge_v3"].set_index("game_id")["pred_margin"].rename("ridge_v3")
        d = d.join(o)
    d = d[d["close"].notna()].copy()
    d["cl"] = d["season"].astype(str) + "_" + d["week"].astype(str)
    t = d[d["season"].isin(TEST)].copy()
    res = {"n_games": int(len(t)), "market_rmse": float(np.sqrt(np.mean((t["margin"] - t["close"]) ** 2))),
           "market_mae": float(np.mean(np.abs(t["margin"] - t["close"]))),
           "open_available": int(t["open"].notna().sum())}
    names = [c for c in ["S0 season to date", "S1 last 4 weeks", "S1 last 8 weeks", "S2 half-life 4 weeks", "S2 half-life 16 weeks",
                         "S3 Kalman (estimated drift)", "ridge_v3"] if c in t.columns]
    res["vs_close"], res["vs_open_move"] = {}, {}
    for c in names:
        x = (t[c] - t["close"]).to_numpy()
        y = (t["margin"] - t["close"]).to_numpy()
        b, se = ols_cluster(y, x, t["cl"])
        r = {"slope": fmt(b, se, ["const", "slope"])["slope"], "model_rmse": float(np.sqrt(np.mean((t["margin"] - t[c]) ** 2))),
             "sd_gap": float(np.std(t[c] - t["close"]))}
        res["vs_close"][c] = r
        m = t["open"].notna()
        if m.sum() > 100:
            x = (t.loc[m, c] - t.loc[m, "open"]).to_numpy()
            y = (t.loc[m, "close"] - t.loc[m, "open"]).to_numpy()
            b, se = ols_cluster(y, x, t.loc[m, "cl"])
            res["vs_open_move"][c] = {"slope": fmt(b, se, ["const", "slope"])["slope"], "n": int(m.sum()),
                                      "sd_move": float(np.std(y)), "sd_gap": float(np.std(x))}
    # incremental: form gap (recent minus season) beyond the market, and beyond ridge_v3
    res["form_gap"] = {}
    for gap_name, a, b_ in [("last 4 weeks - season to date", "S1 last 4 weeks", "S0 season to date"),
                            ("half-life 4 weeks - season to date", "S2 half-life 4 weeks", "S0 season to date"),
                            ("Kalman - season to date", "S3 Kalman (estimated drift)", "S0 season to date")]:
        if a not in t.columns:
            continue
        t["gap"] = t[a] - t[b_]
        out = {"sd_gap": float(t["gap"].std())}
        y = (t["margin"] - t["close"]).to_numpy()
        beta, se = ols_cluster(y, np.column_stack([t["gap"], t[b_] - t["close"]]), t["cl"])
        out["vs_close"] = fmt(beta, se, ["const", "gap", "season_rating_minus_close"])
        m = t["open"].notna()
        beta, se = ols_cluster((t.loc[m, "close"] - t.loc[m, "open"]).to_numpy(),
                               np.column_stack([t.loc[m, "gap"], t.loc[m, b_] - t.loc[m, "open"]]), t.loc[m, "cl"])
        out["close_minus_open"] = fmt(beta, se, ["const", "gap", "season_rating_minus_open"])
        if "ridge_v3" in t.columns:
            m3 = t["ridge_v3"].notna()
            y3 = (t.loc[m3, "margin"] - t.loc[m3, "ridge_v3"]).to_numpy()
            beta, se = ols_cluster(y3, t.loc[m3, "gap"].to_numpy(), t.loc[m3, "cl"])
            out["vs_ridge_v3"] = fmt(beta, se, ["const", "gap"])
            beta, se = ols_cluster((t.loc[m3, "margin"] - t.loc[m3, "close"]).to_numpy(),
                                   np.column_stack([t.loc[m3, "gap"], t.loc[m3, "ridge_v3"] - t.loc[m3, "close"]]), t.loc[m3, "cl"])
            out["vs_close_with_ridge_v3"] = fmt(beta, se, ["const", "gap", "ridge_v3_minus_close"])
            # walk-forward: ridge_v3 plus gap, coefficient trained on earlier seasons
            dd = d.copy()
            dd["gap"] = dd[a] - dd[b_]
            dd["resid"] = dd["margin"] - dd["ridge_v3"]
            dd = dd[dd["ridge_v3"].notna() & dd["gap"].notna()]
            pr = wf_ols(dd, "resid", ["gap"], TEST, first_train=2018 - 4)
            dd = dd.loc[pr.index]
            new = dd["ridge_v3"] + pr
            e0, e1 = dd["margin"] - dd["ridge_v3"], dd["margin"] - new
            out["wf_ridge_plus_gap"] = {"n": int(len(dd)), "mae_before": float(e0.abs().mean()), "mae_after": float(e1.abs().mean()),
                                       "rmse_before": float(np.sqrt((e0 ** 2).mean())), "rmse_after": float(np.sqrt((e1 ** 2).mean())),
                                       "mae_vs_close_before": float((dd["margin"] - dd["close"]).abs().mean()),
                                       "mean_abs_shift": float(pr.abs().mean())}
        res["form_gap"][gap_name] = out
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_market.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
