"""Analysis B: score rating schemes (season to date, last-N, exponential, Kalman) on margin error.

    python scripts/experiments/form/run_schemes.py grid        # ridge-scheme grid -> data/processed/form_grid.parquet
    python scripts/experiments/form/run_schemes.py score       # tuning on 2014-2017, test 2018-2024 -> JSON + preds

Pre-registration: docs/methodology/preregistration_recent_form.md. Excluded from scoring (information rule: games
of an earlier week not yet labelled at the week's cutoff): 2020 week 13 and 2024 week 17.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR, ROOT  # noqa: E402
from ratings import KalmanFit, Obs, kalman_features, weighted_ratings  # noqa: E402

PROC = ROOT / "data" / "processed"
GRID_FILE = PROC / "form_grid.parquet"
SEASONS = list(range(2011, 2025))
FEATURE_SEASONS = list(range(2012, 2025))
TUNE_SCORE = list(range(2014, 2018))
TEST = list(range(2018, 2025))
EXCLUDE_WEEKS = {(2020, 13), (2024, 17)}
OMEGAS = [0.0, 0.25, 0.5, 0.75]
LAMBDAS = [2.0, 5.0, 10.0, 20.0]
WINDOWS = [2, 3, 4, 6, 8]
HALFLIVES = [2, 4, 8, 16]
N_BOOT = 2000


def configs():
    cs = [("s0", 0.0)] + [("win", n) for n in WINDOWS] + [("exp", h) for h in HALFLIVES]
    return [(s, p, o, l) for (s, p) in cs for o in OMEGAS for l in LAMBDAS]


def _one(cfg):
    scheme, param, omega, lam = cfg
    obs = Obs(seasons=SEASONS)
    df = weighted_ratings(obs, scheme, param, omega, lam, eval_seasons=FEATURE_SEASONS)
    df["scheme"], df["param"], df["omega"], df["lam"] = scheme, param, omega, lam
    return df


def grid():
    PROC.mkdir(parents=True, exist_ok=True)
    cs = configs()
    parts = Parallel(n_jobs=4, verbose=5)(delayed(_one)(c) for c in cs)
    pd.concat(parts, ignore_index=True).to_parquet(GRID_FILE)


def games_frame():
    obs = Obs(seasons=SEASONS)
    g = obs.g[obs.g["game_type"] == "REG"][["game_id", "season", "week", "margin", "hs"]].copy()
    g = g[~g.apply(lambda r: (r.season, r.week) in EXCLUDE_WEEKS, axis=1)]
    return g[g["season"].isin(FEATURE_SEASONS)].reset_index(drop=True)


def stage2(feat: pd.DataFrame, g: pd.DataFrame, test_seasons, cols=("f_pass", "f_rush")):
    """Walk-forward OLS margin ~ field + f_pass + f_rush, trained on seasons 2012..s-1; returns game_id, pred."""
    d = g.merge(feat, on="game_id")
    d["field"] = d["hs"]
    X = d[["field", *cols]].to_numpy(float)
    y = d["margin"].to_numpy(float)
    out = []
    for s in test_seasons:
        tr, te = (d["season"] < s).to_numpy(), (d["season"] == s).to_numpy()
        ok = tr & np.isfinite(X).all(1)
        beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        out.append(pd.DataFrame({"game_id": d["game_id"][te], "pred": X[te] @ beta,
                                 "season": d["season"][te], "week": d["week"][te], "margin": y[te]}))
    return pd.concat(out, ignore_index=True)


def metrics(p: pd.DataFrame) -> dict:
    e = p["margin"] - p["pred"]
    return {"n": int(len(p)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e))}


def paired(pa: pd.DataFrame, pb: pd.DataFrame, rng) -> dict:
    """Squared-error and absolute-error differences A - B (negative = A better), cluster bootstrap by season-week."""
    m = pa.merge(pb, on="game_id", suffixes=("_a", "_b"))
    ea, eb = m["margin_a"] - m["pred_a"], m["margin_b"] - m["pred_b"]
    d_mse, d_mae = (ea ** 2 - eb ** 2).to_numpy(), (ea.abs() - eb.abs()).to_numpy()
    cl = (m["season_a"].astype(str) + "_" + m["week_a"].astype(str)).to_numpy()
    uc, inv = np.unique(cl, return_inverse=True)
    sums = np.array([[d_mse[inv == c].sum(), d_mae[inv == c].sum(), (inv == c).sum()] for c in range(len(uc))])
    res = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(uc), len(uc))
        s = sums[idx].sum(0)
        res.append([s[0] / s[2], s[1] / s[2]])
    res = np.array(res)
    return {"n": int(len(m)), "d_mse": float(d_mse.mean()), "d_mse_ci": [float(np.percentile(res[:, 0], 2.5)), float(np.percentile(res[:, 0], 97.5))],
            "d_mae": float(d_mae.mean()), "d_mae_ci": [float(np.percentile(res[:, 1], 2.5)), float(np.percentile(res[:, 1], 97.5))],
            "d_rmse": float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb ** 2)))}


def score():
    rng = np.random.default_rng(20261202)
    g = games_frame()
    G = pd.read_parquet(GRID_FILE)
    # stage 2 per config, scored on tuning seasons (2014-2017) and test (2018-2024)
    rows, preds = [], {}
    for (scheme, param, omega, lam), f in G.groupby(["scheme", "param", "omega", "lam"]):
        p = stage2(f[["game_id", "f_pass", "f_rush"]], g, TUNE_SCORE + TEST)
        preds[(scheme, param, omega, lam)] = p
        for name, seas in (("tune", TUNE_SCORE), ("test", TEST), ("test_21_24", [2021, 2022, 2023, 2024])):
            q = p[p["season"].isin(seas)]
            rows.append({"scheme": scheme, "param": param, "omega": omega, "lam": lam, "split": name, **metrics(q)})
    table = pd.DataFrame(rows)
    table.to_parquet(PROC / "form_scheme_table.parquet")
    # pick tuned (omega, lam) per (scheme, param) on tuning seasons
    tune = table[table["split"] == "tune"]
    best = tune.loc[tune.groupby(["scheme", "param"])["rmse"].idxmin()][["scheme", "param", "omega", "lam"]]
    chosen = {(r.scheme, r.param): (r.omega, r.lam) for r in best.itertuples()}
    # Kalman S3: hyper-parameters on 2011-2017 likelihood only; S3b the same model with drift forced to zero
    obs = Obs(seasons=SEASONS)
    kfits, kfits0 = {}, {}
    info = {}
    for comp in ("pass", "rush"):
        kf = KalmanFit(obs, comp)
        r = kf.fit(2017)
        r0 = kf.fit(2017, fixq0=True, x0=r.x)
        kfits[comp], kfits0[comp] = KalmanFit.pack(r.x), KalmanFit.pack(r0.x)
        info[comp] = {"params": dict(zip(KalmanFit.PNAMES, map(float, kfits[comp]))), "nll": float(r.fun),
                      "nll_q0": float(r0.fun), "lr_q0": float(2 * (r0.fun - r.fun))}
    kfeat = kalman_features(obs, kfits)
    kfeat0 = kalman_features(obs, {c: np.where(np.arange(9) < 2, 0.0, kfits0[c]) for c in kfits0})
    pk = stage2(kfeat, g, TUNE_SCORE + TEST)
    pk0 = stage2(kfeat0, g, TUNE_SCORE + TEST)
    results = {"chosen": {f"{k[0]}:{k[1]}": v for k, v in chosen.items()}, "kalman": info, "schemes": {}, "paired": {}}
    named = {"S0 season to date": ("s0", 0.0), "S1 last 4 weeks": ("win", 4)}
    for n in WINDOWS:
        named[f"S1 last {n} weeks"] = ("win", n)
    for h in HALFLIVES:
        named[f"S2 half-life {h} weeks"] = ("exp", h)
    use = {}
    for name, key in named.items():
        o, l = chosen[(key[0], float(key[1]))] if (key[0], float(key[1])) in chosen else chosen[key]
        p = preds[(key[0], float(key[1]), o, l)]
        use[name] = p
        results["schemes"][name] = {"omega": o, "lam": l,
                                    "tune": metrics(p[p["season"].isin(TUNE_SCORE)]),
                                    "test": metrics(p[p["season"].isin(TEST)]),
                                    "test_21_24": metrics(p[p["season"].isin([2021, 2022, 2023, 2024])])}
    use["S3 Kalman (estimated drift)"], use["S3b Kalman (drift = 0)"] = pk, pk0
    for name, p in (("S3 Kalman (estimated drift)", pk), ("S3b Kalman (drift = 0)", pk0)):
        results["schemes"][name] = {"tune": metrics(p[p["season"].isin(TUNE_SCORE)]), "test": metrics(p[p["season"].isin(TEST)]),
                                    "test_21_24": metrics(p[p["season"].isin([2021, 2022, 2023, 2024])])}
    # best tuned exponential / window by tuning RMSE (the scheme "the data chose")
    def best_of(prefix):
        c = {k: v["tune"]["rmse"] for k, v in results["schemes"].items() if k.startswith(prefix)}
        return min(c, key=c.get)

    results["data_chose"] = {"window": best_of("S1"), "exp": best_of("S2")}
    test = lambda df: df[df["season"].isin(TEST)]
    base = test(use["S0 season to date"])
    for name, p in use.items():
        if name != "S0 season to date":
            results["paired"][f"{name} minus S0"] = paired(test(p), base, rng)
    results["paired"]["S3 minus S2 (data-chosen)"] = paired(test(use["S3 Kalman (estimated drift)"]), test(use[results["data_chose"]["exp"]]), rng)
    results["paired"]["S3 minus S3b (drift on vs off)"] = paired(test(pk), test(pk0), rng)
    results["paired"]["S1 last 4 minus S2 (data-chosen)"] = paired(test(use["S1 last 4 weeks"]), test(use[results["data_chose"]["exp"]]), rng)
    # save per-game predictions of every named scheme for the market tests
    allp = pd.concat([p.assign(scheme=n) for n, p in use.items()], ignore_index=True)
    allp.to_parquet(PROC / "form_scheme_preds.parquet")
    kfeat.to_parquet(PROC / "form_kalman_feat.parquet")
    kfeat0.to_parquet(PROC / "form_kalman0_feat.parquet")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_schemes.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps({k: v for k, v in results.items() if k != "paired"}, indent=1, default=float)[:6000])
    for k, v in results["paired"].items():
        print(k, round(v["d_mse"], 3), [round(x, 3) for x in v["d_mse_ci"]], "MAE", round(v["d_mae"], 4), [round(x, 4) for x in v["d_mae_ci"]])


if __name__ == "__main__":
    {"grid": grid, "score": score}[sys.argv[1]]()
