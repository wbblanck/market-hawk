"""TabPFN on top of ridge_v3: ridge prediction as a feature, and TabPFN fit on the ridge's errors.

Pre-registered in docs/methodology/preregistration_hf_review.md (20261202-tabpfn-stack-01), section D. Two modes:

    fit        one (test season, variant): fits the base ridge, its leave-one-season-out predictions for the training
               rows, and TabPFN v2 (local, CPU) for margin and total; writes predictions to --out-dir.
    aggregate  reads every season x variant file in --in-dir and scores the pre-registered tests.

2025 and 2026 are never read. ``--fake`` swaps TabPFN for a sklearn gradient-boosting model to test the plumbing only.

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_stack_backtest.py fit --season 2024 --variant stack
    python scripts/experiments/tabpfn_stack_backtest.py aggregate --in-dir out_stack
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_frame
from nfl_market.models.ridge_model import TARGETS, _targets, ridge_v3
from nfl_market.models.runner import attach_outcomes

SEED = 20261202
TRAIN_SEASONS, N_EST, B = 8, 4, 10_000
VARIANTS = ("stack", "resid")
REF = "ridge_v3_full_history"
OUT_MD = ROOT / "docs" / "results" / "experiments" / "tabpfn_stack_backtest.md"
OUT_JSON = ROOT / "docs" / "results" / "experiments" / "tabpfn_stack_backtest.json"
KEEP = ROOT / "docs" / "results" / "experiments" / "hf_ci" / "tabpfn_stack_predictions.parquet"


def _regressor(fake: bool):
    if fake:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=30, random_state=SEED)
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=SEED, n_estimators=N_EST)


def fit_one(season: int, variant: str, out_dir: Path, fake: bool) -> None:
    if season >= 2025:
        raise SystemExit("test seasons must be <= 2024 (2025 is the locked holdout)")
    t0 = time.time()
    games = load_games(include_weather=True)
    games = games[games.season <= season].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    m = ridge_v3()
    first = int(hist["season"].min())
    rows = hist[hist["season"] > first]
    X_all = m._all_features(hist, rows)
    X_all.index = rows["game_id"].to_numpy()
    feats = list(m.features)
    y_all = _targets(rows)
    ysr = pd.DataFrame({"game_id": rows["game_id"].to_numpy(), **y_all}).set_index("game_id")
    tr_all, te = rows[rows["season"] < season], rows[rows["season"] == season]
    tr = tr_all[tr_all["season"] >= season - TRAIN_SEASONS]
    Xa, Xtr, Xte = (X_all.loc[d["game_id"], feats] for d in (tr_all, tr, te))
    seas_all = tr_all["season"].to_numpy(int)
    ya = {t: ysr.loc[tr_all["game_id"], t].to_numpy(float) for t in TARGETS}
    inner = m._inner(Xa, ya, seas_all, season - 1)
    ridge_te, ridge_oof = {}, {}
    for t in TARGETS:
        alpha = inner[t][0]
        ridge_te[t] = m._make(t, alpha).fit(Xa, ya[t]).predict(Xte)
        oof = pd.Series(np.nan, index=tr_all["game_id"].to_numpy())
        for s in sorted(set(seas_all[(tr_all["season"] >= season - TRAIN_SEASONS).to_numpy()])):
            fit_m, hold = seas_all != s, seas_all == s
            r = m._make(t, alpha).fit(Xa[fit_m], ya[t][fit_m])
            oof.iloc[np.flatnonzero(hold)] = r.predict(Xa[hold])
        ridge_oof[t] = oof.loc[tr["game_id"]].to_numpy(float)
        assert np.isfinite(ridge_oof[t]).all()
    preds = {}
    for t in TARGETS:
        ytr = ysr.loc[tr["game_id"], t].to_numpy(float)
        reg = _regressor(fake)
        tt = time.time()
        if variant == "stack":
            reg.fit(np.column_stack([Xtr.to_numpy(float), ridge_oof[t]]), ytr)
            preds[t] = np.asarray(reg.predict(np.column_stack([Xte.to_numpy(float), ridge_te[t]])), float)
        else:
            reg.fit(Xtr.to_numpy(float), ytr - ridge_oof[t])
            preds[t] = ridge_te[t] + np.asarray(reg.predict(Xte.to_numpy(float)), float)
        print(f"  {season} {variant} {t}: n_train={len(Xtr)} {time.time() - tt:.0f}s", flush=True)
    end = tr["label_available_at_utc"].max()
    out = pd.concat([
        prediction_frame(te, f"tabpfn_{variant}", end, pred_margin=preds["margin"], pred_total=preds["total"]),
        prediction_frame(te, REF, tr_all["label_available_at_utc"].max(), pred_margin=ridge_te["margin"],
                         pred_total=ridge_te["total"])], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{variant}_{season}.parquet", index=False)
    print(f"season {season} {variant} done in {time.time() - t0:.0f}s", flush=True)


def aggregate(in_dir: Path, bootstrap: int) -> None:
    from qb_hier_backtest import clustered_slopes, slope

    files = {(v, s): in_dir / f"{v}_{s}.parquet" for v in VARIANTS for s in range(2015, 2025)}
    missing = [f"{v}_{s}" for (v, s), p in files.items() if not p.exists()]
    if missing:
        raise SystemExit(f"missing season files: {missing}")
    preds = pd.concat([pd.read_parquet(p) for p in files.values()], ignore_index=True).drop_duplicates(["game_id", "model_id"])
    assert preds["season"].max() <= 2024
    games = load_games()
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    df = attach_outcomes(preds, games).merge(lines, on="game_id")
    g = games.set_index("game_id")
    cands = [f"tabpfn_{v}" for v in VARIANTS]
    rows = []
    for target, pcol, line, res in (("margin", "pred_margin", "spread_line", "margin"),
                                    ("total", "pred_total", "total_line", "total")):
        w = df.pivot(index="game_id", columns="model_id", values=pcol)[cands + [REF]]
        w = w.join(df.drop_duplicates("game_id").set_index("game_id")[[line, res]]).dropna()
        w["season"], w["week"] = g.loc[w.index, "season"], g.loc[w.index, "week"]
        w["y"] = w[res] - w[line]
        for c in cands + [REF]:
            w[f"x_{c}"] = w[c] - w[line]
        bs = clustered_slopes(w, cands + [REF], bootstrap, SEED)
        y = w["y"].to_numpy()
        for c in cands:
            x = w[f"x_{c}"].to_numpy()
            pick = (np.abs(x) >= 1.5) & (y != 0)
            k, n = int((np.sign(x) == np.sign(y))[pick].sum()), int(pick.sum())
            r = {"variant": c, "target": target, "n": len(w), "slope": slope(x, y),
                 "slope_lo95": float(np.quantile(bs[c], 0.05)), "p1": float(np.mean(bs[c] <= 0)),
                 "picks": n, "hit": k / n if n else np.nan,
                 "p2": float(binomtest(k, n, 0.5238, alternative="greater").pvalue) if n else 1.0,
                 "slope_ridge": slope(w[f"x_{REF}"].to_numpy(), y),
                 "diff_slope_lo95": float(np.quantile(bs[c] - bs[REF], 0.05))}
            for name, mask in (("2015_2019", w.season <= 2019), ("2020_2024", w.season >= 2020)):
                d = w[mask]
                r[f"slope_{name}"] = slope(d[f"x_{c}"].to_numpy(), d["y"].to_numpy())
            err = (w[c] - w[res]).abs() - (w[REF] - w[res]).abs()
            rng = np.random.default_rng(SEED)
            bm = err.to_numpy()[rng.integers(0, len(err), size=(bootstrap, len(err)))].mean(1)
            r.update({"mae": float((w[c] - w[res]).abs().mean()), "mae_ridge": float((w[REF] - w[res]).abs().mean()),
                      "mae_diff": float(err.mean()), "mae_diff_ci95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))]})
            rows.append(r)
    q = np.array([max(r["p1"], r["p2"]) for r in rows])
    order = np.argsort(q)
    holm, alive = np.zeros(len(rows), bool), True
    for rank, i in enumerate(order):  # Holm step-down at family alpha 0.05
        alive = alive and q[i] <= 0.05 / (len(rows) - rank)
        holm[i] = alive
    for r, h in zip(rows, holm):
        r["holm_significant"] = bool(h)
        r["pass"] = bool(h and r["slope"] > r["slope_ridge"] and r["slope_2015_2019"] > 0 and r["slope_2020_2024"] > 0)
    t = pd.DataFrame(rows)
    OUT_JSON.write_text(json.dumps(rows, indent=1, default=float))
    preds.to_parquet(KEEP, index=False)  # model outputs only, no odds
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    cols = ["variant", "target", "n", "slope", "slope_lo95", "p1", "picks", "hit", "p2", "slope_ridge",
            "diff_slope_lo95", "slope_2015_2019", "slope_2020_2024", "holm_significant", "pass"]
    L = ["# TabPFN on top of ridge_v3", "",
         "Experiment `20261202-tabpfn-stack-01`, pre-registered in "
         "[preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section D). Base ridge = "
         "`ridge_v3` fit on all earlier games (the all-history reference); `tabpfn_stack` adds the ridge's out-of-fold "
         "prediction as a feature, `tabpfn_resid` fits the ridge's errors. TabPFN v2, 8-season window, 4 estimators, seed "
         f"{SEED}, test seasons 2015-2024, line = nflverse spread_line / total_line, one-sided 95% bounds, season-week "
         f"cluster bootstrap with {bootstrap} draws, Holm over the four variant-target tests. 2025 not read.", "",
         "## Beyond the line (primary)", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    L += ["", "## MAE against the base ridge (secondary; negative = variant better)", "",
          "| variant | target | MAE variant | MAE base ridge | difference | 95% CI |", "|---|---|---|---|---|---|"]
    L += [f"| {r['variant']} | {r['target']} | {r['mae']:.3f} | {r['mae_ridge']:.3f} | {r['mae_diff']:.3f} | "
          f"[{r['mae_diff_ci95'][0]:.3f}, {r['mae_diff_ci95'][1]:.3f}] |" for r in rows]
    L += ["", "Verdict: " + ("at least one variant-target passes (lead only; forward confirmation required)."
                             if t["pass"].any() else "no variant-target passes; kill rule applies."), ""]
    OUT_MD.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--season", type=int, required=True)
    f.add_argument("--variant", choices=VARIANTS, required=True)
    f.add_argument("--out-dir", default="out_stack")
    f.add_argument("--fake", action="store_true", help="test only: sklearn GBM instead of TabPFN")
    a = sub.add_parser("aggregate")
    a.add_argument("--in-dir", default="out_stack")
    a.add_argument("--bootstrap", type=int, default=B)
    args = ap.parse_args()
    if args.mode == "fit":
        fit_one(args.season, args.variant, Path(args.out_dir), args.fake)
    else:
        aggregate(Path(args.in_dir), args.bootstrap)


if __name__ == "__main__":
    main()
