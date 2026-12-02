"""TabPFN v2 against ridge_v3 on game margin and total.

Pre-registered in docs/methodology/preregistration_hf_review.md (20261202-tabpfn-01), section B. One fit per test
season on all earlier seasons' labelled games, features at T = kickoff - 24h (ridge_v3 feature set, no line feature),
walk-forward 2015-2024. 2025 and 2026 are never read. Needs the TabPFN v2 weights from huggingface.co, so it runs
in GitHub Actions (``.github/workflows/hf-tests.yml``); local inference only, CPU.

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_backtest.py [--seasons 2015-2024]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd

from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.distributions import calibration as cal
from nfl_market.distributions.evaluate import evaluate_distributions
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_frame, prediction_time
from nfl_market.models.ridge_model import TARGETS, _targets, ridge_v3
from nfl_market.models.runner import attach_outcomes, paired_bootstrap

OUT_MD = ROOT / "docs" / "results" / "experiments" / "tabpfn_backtest.md"
OUT_JSON = ROOT / "docs" / "results" / "experiments" / "tabpfn_backtest.json"
SEED = 20261202
RIDGE, TABPFN = "ridge_v3_annual", "tabpfn_v2"


def _ver() -> str:
    try:
        return version("tabpfn")
    except PackageNotFoundError:
        return "not installed"


def as_of_check(m, games: pd.DataFrame, X_all: pd.DataFrame, n: int = 12) -> dict:
    """Features of sampled rows are identical when built from history truncated at their own T."""
    rng = np.random.default_rng(SEED)
    cand = games[(games.season >= 2005) & labelled(games)]
    pick = cand.iloc[rng.choice(len(cand), n, replace=False)]
    bad = 0
    for _, r in pick.iterrows():
        T = prediction_time(pick.loc[[r.name]]).iloc[0]
        h = games[labelled(games) & (games["label_available_at_utc"] < T)].sort_values(["kickoff_utc", "game_id"])
        m2 = ridge_v3()
        row = games.loc[[r.name]].copy()
        got = m2._all_features(h.reset_index(drop=True), row)[list(m.features)].iloc[0].to_numpy(float)
        want = X_all.loc[r["game_id"], list(m.features)].to_numpy(float)
        bad += not np.allclose(got, want, equal_nan=True, atol=1e-9)
    return {"rows_checked": n, "mismatches": int(bad)}


def tabpfn_regressor(n_estimators: int = 0):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    kw = {"n_estimators": n_estimators} if n_estimators else {}
    return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=SEED, **kw)


def native_scores(reg, X_te: np.ndarray, y_te: np.ndarray, line: np.ndarray) -> dict:
    """Mean -log pmf of the integer outcome, 80% coverage and P(y > line) from TabPFN's own predictive distribution."""
    import torch

    q = reg.predict(X_te, output_type="quantiles", quantiles=[0.1, 0.9])
    lo, hi = np.asarray(q[0], float), np.asarray(q[1], float)
    full = reg.predict(X_te, output_type="full")
    crit, logits = full["criterion"], full["logits"]
    cdf = lambda v: crit.cdf(logits, torch.as_tensor(v, dtype=logits.dtype)[:, None]).squeeze(-1).detach().cpu().numpy()  # noqa: E731
    pmf = np.maximum(cdf(y_te + 0.5) - cdf(y_te - 0.5), 1e-12)
    p_gt_line = 1.0 - cdf(line)
    return {"neglogpmf": -np.log(pmf), "cover80": (y_te >= lo) & (y_te <= hi), "p_gt_line": p_gt_line}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2015-2024")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--train-seasons", type=int, default=0, help="train on the most recent N seasons only (0 = all)")
    ap.add_argument("--n-estimators", type=int, default=0, help="TabPFN ensemble size (0 = package default)")
    ap.add_argument("--out", default=str(OUT_MD))
    args = ap.parse_args()
    a, _, b = args.seasons.partition("-")
    seasons = list(range(int(a), int(b or a) + 1))
    if max(seasons) >= 2025:
        raise SystemExit("test seasons must be <= 2024 (2025 is the locked holdout)")
    t0 = time.time()
    games = load_games(include_weather=True)
    games = games[games.season <= max(seasons)].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    hist = games.loc[labelled(games)].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    m = ridge_v3()
    m_full = ridge_v3()
    first = int(hist["season"].min())
    rows = hist[hist["season"] > first]
    X_all = m._all_features(hist, rows)
    X_all.index = rows["game_id"].to_numpy()
    asof = as_of_check(m, hist, X_all)
    print("as-of check", asof, flush=True)
    if asof["mismatches"]:
        raise SystemExit(f"features are not as-of: {asof}")
    y_all = _targets(rows)
    ysr = pd.DataFrame({"game_id": rows["game_id"].to_numpy(), **{k: v for k, v in y_all.items()}}).set_index("game_id")
    lines = load_nflverse_lines().set_index("game_id")[["spread_line", "total_line"]]
    feats = list(m.features)
    out, nat, timing = [], [], {}
    for S in seasons:
        tr = tr_all = rows[rows["season"] < S]
        if args.train_seasons:
            tr = tr[tr["season"] >= S - args.train_seasons]
        te = rows[rows["season"] == S]
        Xtr, Xte = X_all.loc[tr["game_id"], feats], X_all.loc[te["game_id"], feats]
        ytr = {t: ysr.loc[tr["game_id"], t].to_numpy(float) for t in TARGETS}
        seas = tr["season"].to_numpy(int)
        inner = m._inner(Xtr, ytr, seas, S - 1)
        preds = {}
        for t in TARGETS:
            r = m._make(t, inner[t][0]).fit(Xtr, ytr[t])
            preds[t] = r.predict(Xte)
        out.append(prediction_frame(te, RIDGE, tr["label_available_at_utc"].max(), pred_margin=preds["margin"],
                                    pred_total=preds["total"], pred_margin_sd=inner["margin"][1],
                                    pred_total_sd=inner["total"][1]))
        if args.train_seasons:  # secondary reference: the production-style ridge on all earlier history
            Xa = X_all.loc[tr_all["game_id"], feats]
            ya = {t: ysr.loc[tr_all["game_id"], t].to_numpy(float) for t in TARGETS}
            inner_a = m_full._inner(Xa, ya, tr_all["season"].to_numpy(int), S - 1)
            pa = {t: m_full._make(t, inner_a[t][0]).fit(Xa, ya[t]).predict(Xte) for t in TARGETS}
            out.append(prediction_frame(te, "ridge_v3_full_history", tr_all["label_available_at_utc"].max(),
                                        pred_margin=pa["margin"], pred_total=pa["total"]))
        tp, nsc = {}, {}
        t1 = time.time()
        for t in TARGETS:
            reg = tabpfn_regressor(args.n_estimators)
            tt = time.time()
            reg.fit(Xtr.to_numpy(float), ytr[t])
            Xn = Xte.to_numpy(float)
            tp[t] = reg.predict(Xn, output_type="mean")
            print(f"  {S} {t}: n_train={len(Xtr)} predict {time.time() - tt:.0f}s", flush=True)
            yt = ysr.loc[te["game_id"], t].to_numpy(float)
            ln = lines.reindex(te["game_id"])["spread_line" if t == "margin" else "total_line"].to_numpy(float)
            try:
                nsc[t] = native_scores(reg, Xn, yt, ln.astype(float))
            except Exception as exc:  # noqa: BLE001 -- secondary metrics only
                print(f"native scores failed ({t}): {exc!r}", flush=True)
        timing[S] = time.time() - t1
        out.append(prediction_frame(te, TABPFN, tr["label_available_at_utc"].max(), pred_margin=tp["margin"],
                                    pred_total=tp["total"]))
        for t, d in nsc.items():
            nat.append(pd.DataFrame({"game_id": te["game_id"].to_numpy(), "season": S, "target": t,
                                     "neglogpmf": d["neglogpmf"], "cover80": d["cover80"], "p_gt_line": d["p_gt_line"]}))
        print(f"season {S} done: ridge n_train={len(tr)}, tabpfn seconds={timing[S]:.0f}", flush=True)

    preds = pd.concat(out, ignore_index=True)
    natdf = pd.concat(nat, ignore_index=True) if nat else pd.DataFrame()
    A = attach_outcomes(preds, games)
    res = {"as_of": asof, "tabpfn_version": _ver(), "seconds_tabpfn": timing}
    boots = []
    for metric, t in (("abs_margin", "margin"), ("abs_total", "total")):
        bb = paired_bootstrap(preds, games, TABPFN, RIDGE, metric, B=args.bootstrap, seed=SEED)
        d = A.pivot_table(index="game_id", columns="model_id", values=f"pred_{t}")
        y = A.drop_duplicates("game_id").set_index("game_id")[t]
        mae = {c: float((d[c] - y.loc[d.index]).abs().mean()) for c in d.columns}
        # one-sided 95% upper bound of (TabPFN - ridge)
        loss = ((d[TABPFN] - y.loc[d.index]).abs() - (d[RIDGE] - y.loc[d.index]).abs()).dropna().to_numpy()
        rng = np.random.default_rng(SEED)
        up = float(np.quantile(loss[rng.integers(0, len(loss), size=(args.bootstrap, len(loss)))].mean(1), 0.95))
        boots.append({"target": t, "mae_ridge_full_history": mae.get("ridge_v3_full_history"), "n": bb["n_games"], "mae_ridge": mae[RIDGE], "mae_tabpfn": mae[TABPFN],
                      "diff": bb["diff"], "upper95_one_sided": up, "ci95": [bb["lo"], bb["hi"]]})
    res["mae"] = boots

    # production distribution (margin k1, total t) applied to the ridge predictions, 2018+
    prod = {}
    for t, fam in (("margin", "k1"), ("total", "t")):
        try:
            tab = evaluate_distributions(A[A.model_id == RIDGE], fam, target=t)["summary"]
            prod[t] = float(tab[tab.season.astype(str) == "all"]["log_score"].iloc[0])
        except Exception as exc:  # noqa: BLE001
            prod[t] = None
            print(f"production distribution ({fam}) failed: {exc!r}", flush=True)
    sec = []
    for t in TARGETS:
        d = natdf[(natdf.target == t) & (natdf.season >= 2018)] if len(natdf) else natdf
        sec.append({"target": t, "tabpfn_neglogpmf_2018_2024": float(d.neglogpmf.mean()) if len(d) else None,
                    "production_neglogpmf_2018_2024": prod[t],
                    "tabpfn_cover80": float(d.cover80.mean()) if len(d) else None})
        if len(natdf):
            g = A[(A.model_id == TABPFN)].drop_duplicates("game_id").set_index("game_id")
            dd = natdf[natdf.target == t].set_index("game_id")
            ln = lines.reindex(dd.index)["spread_line" if t == "margin" else "total_line"]
            yy = g.loc[dd.index, t]
            line_ref = ln  # nflverse spread_line is the expected home margin, so home covers when margin > line
            ok = (yy != line_ref) & ln.notna()
            sec[-1]["tabpfn_brier_over_line"] = float(np.mean((dd.p_gt_line[ok] - (yy[ok] > line_ref[ok])) ** 2))
    res["secondary"] = sec
    # pass rule
    verdicts = []
    for r, s in zip(boots, sec):
        ok_mae = r["upper95_one_sided"] < 0 and (r["mae_ridge"] - r["mae_tabpfn"]) >= 0.05
        ok_lp = (s["tabpfn_neglogpmf_2018_2024"] is not None and s["production_neglogpmf_2018_2024"] is not None
                 and s["tabpfn_neglogpmf_2018_2024"] <= s["production_neglogpmf_2018_2024"])
        verdicts.append({"target": r["target"], "mae_rule": bool(ok_mae), "logpmf_rule": bool(ok_lp)})
    res["holm_note"] = "per-target MAE bounds are one-sided 95%; the 97.5% bound (Holm over two targets) decides the verdict"
    # Holm-strict check (97.5%)
    strict = []
    for t, metric in (("margin", "abs_margin"), ("total", "abs_total")):
        d = A.pivot_table(index="game_id", columns="model_id", values=f"pred_{t}")
        y = A.drop_duplicates("game_id").set_index("game_id")[t]
        loss = ((d[TABPFN] - y.loc[d.index]).abs() - (d[RIDGE] - y.loc[d.index]).abs()).dropna().to_numpy()
        rng = np.random.default_rng(SEED)
        strict.append(float(np.quantile(loss[rng.integers(0, len(loss), size=(args.bootstrap, len(loss)))].mean(1), 0.975)))
    for v, u in zip(verdicts, strict):
        v["upper975"] = u
        v["pass"] = bool(v["mae_rule"] and v["logpmf_rule"] and u < 0)
    res["verdict"] = verdicts
    preds.to_parquet(ROOT / "data" / "processed" / "tabpfn_oof_predictions.parquet", index=False)
    keep = ROOT / "docs" / "results" / "experiments" / "hf_ci"
    keep.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(keep / "tabpfn_oof_predictions.parquet", index=False)  # model outputs only, no odds
    if len(natdf):
        natdf.to_csv(keep / "tabpfn_native_scores.csv.gz", index=False)

    L = ["# TabPFN v2 against ridge_v3", "",
         "Experiment `20261202-tabpfn-01`, pre-registered in "
         "[preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section B). Generated "
         f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `scripts/experiments/tabpfn_backtest.py` in GitHub "
         f"Actions. `tabpfn=={res['tabpfn_version']}`, v2 weights, CPU, seed {SEED}. Test seasons {seasons[0]}-{seasons[-1]}, "
         f"one fit per season (training window: {args.train_seasons or 'all earlier'} seasons, n_estimators {args.n_estimators or 'default'}), T = kickoff - 24h, ridge_v3 features, no line feature. 2025 not read. "
         f"Runtime {time.time() - t0:.0f}s.", "",
         f"As-of feature check: {asof['mismatches']} mismatches in {asof['rows_checked']} sampled rows.", "",
         "## MAE (paired bootstrap on games; negative difference = TabPFN better)", "",
         "| target | games | ridge_v3 (window control) | TabPFN v2 | difference | 95% CI | one-sided 95% upper | ridge_v3 all history (reference) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in boots:
        L.append(f"| {r['target']} | {r['n']} | {r['mae_ridge']:.3f} | {r['mae_tabpfn']:.3f} | {r['diff']:.3f} | "
                 f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | {r['upper95_one_sided']:.3f} | "
                 f"{'-' if r['mae_ridge_full_history'] is None else format(r['mae_ridge_full_history'], '.3f')} |")
    L += ["", "## Distribution quality, 2018-2024 (mean -log pmf of the integer outcome, lower is better)", "",
          "| target | TabPFN native | production (ridge_v3 + k1/t) | TabPFN 80% interval coverage | TabPFN Brier P(y > line) |",
          "|---|---|---|---|---|"]
    for s in sec:
        f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        L.append(f"| {s['target']} | {f(s['tabpfn_neglogpmf_2018_2024'])} | {f(s['production_neglogpmf_2018_2024'])} | "
                 f"{f(s['tabpfn_cover80'])} | {f(s.get('tabpfn_brier_over_line'))} |")
    L += ["", "## Pass rule (per target)", "",
          "| target | gain >= 0.05 and upper95 < 0 | -log pmf no worse than production | 97.5% upper bound (Holm) | verdict |",
          "|---|---|---|---|---|"]
    for v in verdicts:
        L.append(f"| {v['target']} | {v['mae_rule']} | {v['logpmf_rule']} | {v['upper975']:.3f} | "
                 f"**{'pass' if v['pass'] else 'fail'}** |")
    L += ["", f"Seconds in TabPFN per season: {json.dumps({k: round(v) for k, v in timing.items()})}", ""]
    Path(args.out).write_text("\n".join(L) + "\n")
    Path(str(OUT_JSON)).write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L[-14:]))


if __name__ == "__main__":
    main()
