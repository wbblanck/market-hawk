"""qb_hier_v1: does a partially pooled QB rating add information beyond the close?

Pre-registered in docs/methodology/preregistration_hf_review.md (20261202-qb-hier-01), section A. Candidate
``ridge_v3_qbh`` = ``ridge_v3`` with only ``home/away_qb_epa`` replaced by a decayed normal-normal posterior mean
(group prior = draft round x experience, opponent-adjusted, hyperparameters from training seasons only).
Walk-forward 2015-2024, 2025 never read.

    python scripts/experiments/qb_hier_backtest.py [--seasons 2015-2024] [--bootstrap 10000]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from nfl_market.data.games import franchise, load_games, load_nflverse_lines
from nfl_market.data.nflverse_depth import load_depth, qb_depth
from nfl_market.features.external import QB_REPLACEMENT, _fr
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_time, to_ns
from nfl_market.models.ridge_model import WeatherRidge, ridge_v3
from nfl_market.models.runner import attach_outcomes, metrics_table, paired_bootstrap, run_walkforward

OUT_MD = ROOT / "docs" / "results" / "experiments" / "qb_hier_backtest.md"
OUT_JSON = ROOT / "docs" / "results" / "experiments" / "qb_hier_backtest.json"
OUT_PRED = ROOT / "data" / "processed" / "qb_hier_oof_predictions.parquet"
RHOS = (0.80, 0.90, 0.95, 1.00)
K0S = (100.0, 200.0, 400.0, 800.0)
MU_SHRINK = 500.0
SEED = 20261202
DRAFT_URL = "https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.parquet"
QB_TABLE: pd.DataFrame | None = None
STATS = {"out": 0, "rated": 0, "hyper": {}}


def draft_rounds() -> dict:
    p = ROOT / "data" / "raw" / "nflverse_ext" / "qb_draft_rounds.parquet"
    if not p.exists():
        import httpx

        r = httpx.get(DRAFT_URL, follow_redirects=True, timeout=120)
        r.raise_for_status()
        d = pd.read_parquet(io.BytesIO(r.content))
        d = d[(d["position"] == "QB") & d["gsis_id"].notna() & (d["season"] <= 2024)]
        d[["gsis_id", "round", "season"]].to_parquet(p, index=False)
    d = pd.read_parquet(p)
    return dict(zip(d["gsis_id"], d["round"]))


def round_bucket(r) -> int:
    if r is None or not np.isfinite(r):
        return 3
    return 0 if r == 1 else 1 if r <= 3 else 2


class QBHier:
    """Rating builder bound to one training history (only labelled games with label < T contribute)."""

    _fit_cache: dict = {}

    def __init__(self, hist: pd.DataFrame, panels: dict, rounds: dict):
        hist = hist.loc[labelled(hist)]
        if len(hist) and is_holdout(hist["game_id"]).any():
            raise ValueError("QBHier: holdout games in history")
        qb = panels["qb"].merge(
            hist[["game_id", "season", "kickoff_utc", "label_available_at_utc", "home_franchise", "away_franchise"]],
            on="game_id", how="inner", suffixes=("_p", ""))
        qb["fr"] = franchise(qb["team"]).astype(str)
        qb["opp"] = np.where(qb["fr"] == qb["home_franchise"], qb["away_franchise"], qb["home_franchise"])
        qb = qb[qb["dropbacks"] > 0].copy()
        qb["raw"] = qb["qb_epa"] / qb["dropbacks"]
        # opponent pass EPA allowed per play over its previous 8 games (point-in-time)
        tm = panels["team"].merge(hist[["game_id", "kickoff_utc"]], on="game_id")
        tm["fr"] = franchise(tm["team"]).astype(str)
        tm = tm.sort_values(["fr", "kickoff_utc"])
        g = tm.groupby("fr", sort=False)
        num = g["pass_epa_def"].transform(lambda s: s.rolling(8, min_periods=3).sum().shift(1))
        den = g["pass_plays_def"].transform(lambda s: s.rolling(8, min_periods=3).sum().shift(1))
        tm["opp_def"] = num / den
        qb = qb.merge(tm[["game_id", "fr", "opp_def"]].rename(columns={"fr": "opp"}), on=["game_id", "opp"], how="left")
        qb = qb.sort_values(["player_id", "label_available_at_utc", "game_id"]).reset_index(drop=True)
        first = qb.groupby("player_id")["season"].transform("min")
        qb["exp"] = np.where(first <= 1999, 3, np.minimum(qb["season"] - first, 3)).astype(int)
        qb["rb"] = qb["player_id"].map(lambda p: round_bucket(rounds.get(p)))
        qb["grp"] = qb["rb"] * 4 + qb["exp"]
        self.first = qb.groupby("player_id")["season"].min().to_dict()
        self.rounds = rounds
        complete = sorted(hist.loc[hist["game_type"] == "SB", "season"].unique().tolist())
        self.fit_seasons = [s for s in complete]
        self.qb = qb
        self._hyper()
        self._arrays()

    # --------------------------------------------------------------- fitting on complete seasons only
    def _hyper(self) -> None:
        key = tuple(self.fit_seasons)
        if key in QBHier._fit_cache:
            self.beta, self.opp_mean, self.mu, self.rho, self.k0 = QBHier._fit_cache[key]
            return
        d = self.qb[self.qb["season"].isin(self.fit_seasons) & self.qb["opp_def"].notna()]
        if len(d) < 200:
            self.beta, self.opp_mean = 0.0, 0.0
            self.mu, self.rho, self.k0 = np.zeros(16), 0.95, 200.0
            QBHier._fit_cache[key] = (self.beta, self.opp_mean, self.mu, self.rho, self.k0)
            return
        w = d["dropbacks"].to_numpy(float)
        x, y = d["opp_def"].to_numpy(float), d["raw"].to_numpy(float)
        self.opp_mean = float(np.average(x, weights=w))
        xm, ym = self.opp_mean, float(np.average(y, weights=w))
        self.beta = float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
        fit = self.qb[self.qb["season"].isin(self.fit_seasons)].copy()
        fit["y"] = self._adj(fit)
        w = fit["dropbacks"].to_numpy(float)
        overall = float(np.average(fit["y"], weights=w))
        mu = np.full(16, overall)
        for g_, gd in fit.groupby("grp"):
            n = gd["dropbacks"].sum()
            mu[int(g_)] = (np.sum(gd["dropbacks"] * gd["y"]) + MU_SHRINK * overall) / (n + MU_SHRINK)
        self.mu = mu
        allq = self.qb.copy()
        allq["y"] = self._adj(allq)
        best = None
        for rho in RHOS:
            A, B = self._recursion(allq, rho)
            n = allq["dropbacks"].to_numpy(float)
            m = allq["season"].isin(self.fit_seasons).to_numpy()
            for k0 in K0S:
                theta = (k0 * mu[allq["grp"].to_numpy()] + B) / (k0 + A)
                loss = float(np.sum(n[m] * (allq["y"].to_numpy()[m] - theta[m]) ** 2) / n[m].sum())
                if best is None or loss < best[0]:
                    best = (loss, rho, k0)
        self.rho, self.k0 = best[1], best[2]
        QBHier._fit_cache[key] = (self.beta, self.opp_mean, self.mu, self.rho, self.k0)
        STATS["hyper"][str(self.fit_seasons[-1])] = {"rho": self.rho, "k0": self.k0, "beta": round(self.beta, 3),
                                                      "loss": round(best[0], 4)}

    def _adj(self, d: pd.DataFrame) -> np.ndarray:
        adj = (d["opp_def"].fillna(self.opp_mean) - self.opp_mean).to_numpy(float)
        return d["raw"].to_numpy(float) - self.beta * adj

    @staticmethod
    def _recursion(d: pd.DataFrame, rho: float) -> tuple[np.ndarray, np.ndarray]:
        """A, B *before* each row's game (rows sorted by player then label)."""
        pid = d["player_id"].to_numpy()
        n, y = d["dropbacks"].to_numpy(float), d["y"].to_numpy(float)
        A, B = np.zeros(len(d)), np.zeros(len(d))
        a = b = 0.0
        for i in range(len(d)):
            if i == 0 or pid[i] != pid[i - 1]:
                a = b = 0.0
            A[i], B[i] = a, b
            a, b = rho * a + n[i], rho * b + n[i] * y[i]
        return A, B

    def _arrays(self) -> None:
        d = self.qb.copy()
        d["y"] = self._adj(d)
        self.players: dict = {}
        pid = d["player_id"].to_numpy()
        n, y = d["dropbacks"].to_numpy(float), d["y"].to_numpy(float)
        lab = to_ns(d["label_available_at_utc"])
        start = 0
        for i in range(1, len(d) + 1):
            if i == len(d) or pid[i] != pid[start]:
                a, b = [0.0], [0.0]
                for j in range(start, i):
                    a.append(self.rho * a[-1] + n[j])
                    b.append(self.rho * b[-1] + n[j] * y[j])
                self.players[pid[start]] = (lab[start:i], np.array(a), np.array(b))
                start = i

    def rating(self, pid, T_ns: int, season: int) -> float:
        pl = self.players.get(pid)
        first = self.first.get(pid, season)
        exp = 3 if first <= 1999 else min(max(season - first, 0), 3)
        grp = round_bucket(self.rounds.get(pid)) * 4 + exp
        if pl is None:
            return float(self.mu[grp])
        m = int(np.searchsorted(pl[0], T_ns, side="left"))
        return float((self.k0 * self.mu[grp] + pl[2][m]) / (self.k0 + pl[1][m]))


class QBHierRidge(WeatherRidge):
    def __init__(self, model_id: str = "ridge_v3_qbh"):
        super().__init__(model_id)
        self._qbh = None
        self._qbh_ref = None
        self._rounds = draft_rounds()

    def _all_features(self, hist, rows):
        X = super()._all_features(hist, rows)
        if self._qbh_ref is not hist:
            from nfl_market.features.external import default_panels

            self._qbh, self._qbh_ref = QBHier(hist, default_panels(), self._rounds), hist
        qbh, ext = self._qbh, self._ext
        T = to_ns(prediction_time(rows))
        seasons = rows["season"].to_numpy(int)
        qt = QB_TABLE.set_index("game_id").reindex(rows["game_id"].to_numpy())
        for side in ("home", "away"):
            frs = _fr(rows, side)
            out = (X[f"{side}_qb_out"] == 1).to_numpy()
            vals = X[f"{side}_qb_epa"].to_numpy(float).copy()
            q1, q2 = qt[f"{side}_qb1"].to_numpy(), qt[f"{side}_qb2"].to_numpy()
            for i in range(len(rows)):
                st = ext.starters.get(frs[i])
                k = int(np.searchsorted(st[0], T[i], side="left")) if st is not None else 0
                starter = st[1][k - 1] if k > 0 else None
                if starter is None:
                    continue
                if not out[i]:
                    vals[i] = qbh.rating(starter, int(T[i]), int(seasons[i]))
                    continue
                STATS["out"] += 1
                cand = [p for p in (q1[i], q2[i]) if isinstance(p, str) and p and p != starter]
                if cand:
                    vals[i] = qbh.rating(cand[0], int(T[i]), int(seasons[i]))
                    STATS["rated"] += 1
            X[f"{side}_qb_epa"] = vals
        return X


# ---------------------------------------------------------------- evaluation
def clustered_slopes(df: pd.DataFrame, cands: list[str], B: int, seed: int) -> dict:
    """OLS slope of y on x per candidate, bootstrap over (season, week) clusters, same draws for every candidate."""
    cl = df.groupby(["season", "week"]).ngroup().to_numpy()
    nc = cl.max() + 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(B, nc))
    out = {}
    for c in cands:
        x, y = df[f"x_{c}"].to_numpy(float), df["y"].to_numpy(float)
        s = {k: np.bincount(cl, weights=v, minlength=nc) for k, v in
             {"n": np.ones_like(x), "x": x, "y": y, "xx": x * x, "xy": x * y}.items()}
        n, sx, sy, sxx, sxy = (s[k][idx].sum(1) for k in ("n", "x", "y", "xx", "xy"))
        out[c] = (sxy - sx * sy / n) / (sxx - sx * sx / n)
    return out


def slope(x, y) -> float:
    xm, ym = x.mean(), y.mean()
    return float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))


def evaluate(preds: pd.DataFrame, games: pd.DataFrame, B: int) -> tuple[list[dict], pd.DataFrame]:
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    df = attach_outcomes(preds, games).merge(lines, on="game_id")
    g = games.set_index("game_id")
    rows, results = [], []
    for target, pcol, line, res in (("margin", "pred_margin", "spread_line", "margin"),
                                    ("total", "pred_total", "total_line", "total")):
        w = df.pivot(index="game_id", columns="model_id", values=pcol)
        w = w.join(df.drop_duplicates("game_id").set_index("game_id")[[line, res]]).dropna()
        w["season"], w["week"] = g.loc[w.index, "season"], g.loc[w.index, "week"]
        w["y"] = w[res] - w[line]
        for m in ("ridge_v3", "ridge_v3_qbh"):
            w[f"x_{m}"] = w[m] - w[line]
        bs = clustered_slopes(w, ["ridge_v3", "ridge_v3_qbh"], B, SEED)
        s0, s1 = slope(w["x_ridge_v3"].to_numpy(), w["y"].to_numpy()), slope(w["x_ridge_v3_qbh"].to_numpy(), w["y"].to_numpy())
        p1 = float(np.mean(bs["ridge_v3_qbh"] <= 0))
        diff = bs["ridge_v3_qbh"] - bs["ridge_v3"]
        x = w["x_ridge_v3_qbh"].to_numpy()
        pick = (np.abs(x) >= 1.5) & (w["y"].to_numpy() != 0)
        hit = np.sign(x) == np.sign(w["y"].to_numpy())
        k, n = int(hit[pick].sum()), int(pick.sum())
        p2 = float(binomtest(k, n, 0.5238, alternative="greater").pvalue) if n else 1.0
        half = {}
        for name, mask in (("2015-2019", w.season <= 2019), ("2020-2024", w.season >= 2020)):
            d = w[mask]
            half[name] = slope(d["x_ridge_v3_qbh"].to_numpy(), d["y"].to_numpy())
        rows.append({"target": target, "n": len(w), "slope_ridge_v3": s0, "slope_qbh": s1,
                     "slope_qbh_lo95": float(np.quantile(bs["ridge_v3_qbh"], 0.05)),
                     "diff_slope_lo95": float(np.quantile(diff, 0.05)), "p1": p1,
                     "picks_n": n, "hit_rate": k / n if n else np.nan, "p2": p2,
                     "slope_2015_2019": half["2015-2019"], "slope_2020_2024": half["2020-2024"]})
    order = sorted(range(len(rows)), key=lambda i: max(rows[i]["p1"], rows[i]["p2"]))
    for rank, i in enumerate(order):
        r = rows[i]
        thr = 0.05 / (len(rows) - rank)
        p = max(r["p1"], r["p2"])
        ok = (p <= thr and r["slope_qbh"] > r["slope_ridge_v3"] and r["slope_2015_2019"] > 0 and r["slope_2020_2024"] > 0)
        r.update(p_family=p, holm_threshold=thr, verdict="pass" if ok else "fail")
        if not ok:
            for j in order[rank + 1:]:
                rows[j].update(p_family=max(rows[j]["p1"], rows[j]["p2"]), holm_threshold=0.05 / (len(rows) - order.index(j)),
                               verdict="fail")
            break
    return rows, df


def md(df: pd.DataFrame, nd: int = 4) -> str:
    cols = list(df.columns)
    f = lambda v: f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    global QB_TABLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2015-2024")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    args = ap.parse_args()
    a, _, b = args.seasons.partition("-")
    seasons = list(range(int(a), int(b or a) + 1))
    if max(seasons) >= 2025:
        raise SystemExit("test seasons must be <= 2024 (2025 is the locked holdout)")
    t0 = time.time()
    games = load_games(include_weather=True)
    games = games[games.season <= max(seasons)].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    QB_TABLE = qb_depth(load_depth(), games)
    preds = run_walkforward(games, [ridge_v3(), QBHierRidge()], seasons, verbose=True)
    preds.attrs = {}
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_PRED, index=False)

    rows, df = evaluate(preds, games, args.bootstrap)
    res = pd.DataFrame(rows)
    pooled = metrics_table(preds, games, by=("model_id",))
    boots = pd.DataFrame([paired_bootstrap(preds, games, "ridge_v3_qbh", "ridge_v3", m, B=2000)
                          for m in ("abs_margin", "abs_total")])
    L = ["# qb_hier_v1: hierarchical QB rating backtest", "",
         f"Experiment `20261202-qb-hier-01`, pre-registered in "
         "[preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section A). Generated "
         f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/qb_hier_backtest.py`. "
         f"Runtime {time.time() - t0:.0f}s. Test seasons {seasons[0]}-{seasons[-1]}, T = kickoff - 24h. 2025 not read.", "",
         f"Starter-out game sides seen: {STATS['out']}; replaced by the depth-chart backup's posterior: {STATS['rated']}.", "",
         "## Verdict (primary tests)", "",
         md(res[["target", "n", "slope_ridge_v3", "slope_qbh", "slope_qbh_lo95", "diff_slope_lo95", "p1", "picks_n",
                 "hit_rate", "p2", "slope_2015_2019", "slope_2020_2024", "holm_threshold", "verdict"]]), "",
         "P1: slope of (result - line) on (prediction - line); lower bound is the one-sided 95% bootstrap bound "
         "(season-week clusters). P2: hit rate vs 52.38% where |prediction - line| >= 1.5. Holm over margin and total. "
         "Line = nflverse spread_line / total_line.", "",
         "## Pooled accuracy", "", md(pooled), "",
         "## Paired bootstrap (candidate minus ridge_v3; negative = candidate better)", "", md(boots), "",
         "## Hyperparameters chosen per fit window", "", "```", json.dumps(STATS["hyper"], indent=1), "```", ""]
    OUT_MD.write_text("\n".join(L) + "\n")
    OUT_JSON.write_text(json.dumps({"results": rows}, indent=1, default=float))
    print(res[["target", "slope_ridge_v3", "slope_qbh", "p1", "hit_rate", "p2", "verdict"]].to_string())
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
