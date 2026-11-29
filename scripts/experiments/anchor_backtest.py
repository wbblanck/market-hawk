"""Market-anchored predictions (idea #1) and totals dispersion (idea #3): scoring (research only, 2026-11-29).

Reads the OOF files from ``anchor_oof.py`` and the local AusSportsBetting lines (``asb_lines.py``), writes
``docs/results/experiments/anchor_totals_backtest.md``. Scored games: 2016-2024 regular + postseason games with
an opening line, an nflverse closing line and every model's prediction (2015 OOF is used only to tune blend
weights). 2025 (holdout) and 2026 are never read.

Pre-registered before the first scored run (Bonferroni over the five primary tests, alpha 0.01 each, 99%
week-cluster bootstrap intervals; everything else is descriptive):

* Blend ("anchored") predictions: ``open + w * (model - open)``, one w per target per test season, least
  squares on that model's OOF seasons 2015..s-1, clipped to [0, 1]. Built for ridge_v3, ridge_v3_pace and
  ridge_v2_open (``*_anch``). ridge_v3_resid is anchored by construction.
* P1 / P2: ridge_v3_anch minus ridge_v3, absolute error of margin / total (negative = anchored better).
* P3: ridge_v3_pace minus ridge_v3, absolute total error.
* P4 / P5: mean closing-line value (points) of bets at the *opening* number by ridge_v2_open_anch (honest at
  open), spreads / totals, |prediction - open| >= 1 point. CLV = (close - open) in the bet's direction.
* Bets: side of the prediction vs the line; graded at -110 (win +0.909, loss -1, push 0); close = nflverse
  ``spread_line`` / ``total_line``.
* Totals calibration: Student-t (``distributions.totals.fit_total_t``, the pricing family) fit on each model's
  OOF residuals from seasons before the test season; P(over | no push) at the closing total; calibration slope
  = OLS slope of the actual on the predicted value (1 = right spread, > 1 = predictions too compressed).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import asb_lines

from nfl_market.data.games import load_games
from nfl_market.distributions.totals import (
    fit_total_t,
    total_pmf_discretized,
)
from nfl_market.holdout import is_holdout

OOF = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "results" / "experiments" / "anchor_totals_backtest.md"
SCORE_SEASONS = list(range(2016, 2025))
BASE = ("ridge_v3", "ridge_v3_pace", "ridge_v3_resid", "ridge_v2_open")
ANCH = ("ridge_v3", "ridge_v3_pace", "ridge_v2_open")
B = 2000
WIN = 100 / 110
EDGE_PRIMARY = 1.0
RNG = np.random.default_rng(20261129)


def load() -> tuple[pd.DataFrame, dict]:
    games = load_games()
    games = games[games.season <= 2024]
    raw = pd.read_csv(ROOT / "data" / "raw" / "nflverse_games.csv", usecols=["game_id", "season", "spread_line",
                                                                              "total_line"])
    raw = raw[raw.season <= 2024]
    a = asb_lines.load()
    df = (games[["game_id", "season", "week", "home_score", "away_score"]]
          .merge(raw[["game_id", "spread_line", "total_line"]], on="game_id")
          .merge(pd.DataFrame({"game_id": a.game_id, "open_m": -a.home_line_open, "open_t": a.total_open}),
                 on="game_id"))
    df = df.dropna(subset=["home_score", "spread_line", "total_line", "open_m", "open_t"])
    df["margin"] = df.home_score - df.away_score
    df["total"] = df.home_score + df.away_score
    df = df.rename(columns={"spread_line": "close_m", "total_line": "close_t"})
    assert not is_holdout(df["game_id"]).any()
    oof = {}
    for m in BASE:
        p = pd.read_parquet(OOF / f"anchor_oof_{m}.parquet")
        assert not is_holdout(p["game_id"]).any()
        oof[m] = p.set_index("game_id")[["pred_margin", "pred_total"]]
        df[f"{m}_m"] = df.game_id.map(p.set_index("game_id")["pred_margin"])
        df[f"{m}_t"] = df.game_id.map(p.set_index("game_id")["pred_total"])
    # naive control (added after the first scored run, descriptive only): league mean margin / total of the last
    # 256 games whose result was available before the week's first kickoff
    g = games.dropna(subset=["home_score"]).sort_values("label_available_at_utc")
    gm, gt = (g.home_score - g.away_score).to_numpy(float), (g.home_score + g.away_score).to_numpy(float)
    ko = g.label_available_at_utc.dt.tz_convert(None).to_numpy()
    wk = games.groupby(["season", "week"])["kickoff_utc"].min()
    naive = {}
    for (s_, w_), t in wk.items():
        k = np.searchsorted(ko, t.tz_convert(None).to_datetime64(), side="left")
        if k >= 50:
            naive[(s_, w_)] = (gm[max(0, k - 256):k].mean(), gt[max(0, k - 256):k].mean())
    key = list(zip(df.season, df.week))
    df["naive_m"] = [naive.get(k, (np.nan, np.nan))[0] for k in key]
    df["naive_t"] = [naive.get(k, (np.nan, np.nan))[1] for k in key]
    return df[df.season >= 2015].reset_index(drop=True), oof


def blend(df: pd.DataFrame) -> pd.DataFrame:
    """Add *_anch columns and return the per-season weights."""
    rows = []
    for m in ANCH:
        for t in ("m", "t"):
            col = np.full(len(df), np.nan)
            for s in SCORE_SEASONS:
                tr = df[(df.season < s) & df[f"{m}_{t}"].notna()]
                d, r = tr[f"{m}_{t}"] - tr[f"open_{t}"], tr["margin" if t == "m" else "total"] - tr[f"open_{t}"]
                w = float(np.clip((d * r).sum() / (d * d).sum(), 0, 1))
                te = (df.season == s).to_numpy()
                col[te] = (df.loc[te, f"open_{t}"] + w * (df.loc[te, f"{m}_{t}"] - df.loc[te, f"open_{t}"])).to_numpy()
                rows.append({"model": m, "target": "margin" if t == "m" else "total", "season": s, "w": w})
            df[f"{m}_anch_{t}"] = col
    return pd.DataFrame(rows)


def cluster_boot(df: pd.DataFrame, values: np.ndarray, b: int = B) -> np.ndarray:
    """Bootstrap means of ``values`` resampling (season, week) clusters."""
    key = df["season"].astype(str) + "-" + df["week"].astype(str)
    codes, uniq = pd.factorize(key)
    sums = np.bincount(codes, weights=values, minlength=len(uniq))
    cnts = np.bincount(codes, minlength=len(uniq)).astype(float)
    idx = RNG.integers(0, len(uniq), size=(b, len(uniq)))
    return sums[idx].sum(1) / cnts[idx].sum(1)


def ci(df, v, level=0.95):
    bs = cluster_boot(df, v)
    a = (1 - level) / 2
    return float(np.mean(v)), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a)), float(np.mean(bs >= 0) if np.mean(v) < 0 else np.mean(bs <= 0))


def bets(df: pd.DataFrame, pred: str, t: str, at: str, thr: float) -> pd.DataFrame:
    """Bets of ``pred`` against the ``at`` ('open'/'close') line of target ``t`` ('m'/'t')."""
    line = df[f"{at}_{t}"]
    edge = df[pred] - line
    sel = edge.abs() >= max(thr, 1e-9)
    d = df[sel].copy()
    sgn = np.sign(edge[sel])
    y = d["margin" if t == "m" else "total"]
    res = np.sign(y - line[sel]) * sgn  # +1 win, -1 loss, 0 push
    d["res"] = res
    d["pnl"] = np.where(res > 0, WIN, np.where(res < 0, -1.0, 0.0))
    d["clv"] = (d[f"close_{t}"] - d[f"open_{t}"]) * sgn
    return d


def bet_summary(d: pd.DataFrame, with_clv: bool) -> dict:
    n = len(d)
    w, l = int((d.res > 0).sum()), int((d.res < 0).sum())
    out = {"bets": n, "W-L-P": f"{w}-{l}-{n - w - l}", "win%": 100 * w / max(w + l, 1),
           "ROI%": 100 * d.pnl.mean() if n else np.nan}
    if with_clv and n:
        m, lo, hi, _ = ci(d, d.clv.to_numpy())
        out.update({"CLV pts": m, "CLV 95% CI": f"[{lo:.2f}, {hi:.2f}]", "beat close%": 100 * (d.clv > 0).mean(),
                    "worse%": 100 * (d.clv < 0).mean()})
    return out


def p_over(full: pd.DataFrame, sc: pd.DataFrame, model: str) -> pd.Series:
    """P(over | no push) at the closing total from a t fit on the model's earlier-season residuals (>= 200)."""
    out = pd.Series(np.nan, index=sc.index)
    for s in SCORE_SEASONS:
        prior = full[full.season < s]
        r = (prior["total"] - prior[f"{model}_t"]).dropna()
        if len(r) < 200:
            continue
        tp = fit_total_t(r.to_numpy())
        for i in sc.index[sc.season == s]:
            mu, L = sc.at[i, f"{model}_t"], sc.at[i, "close_t"]
            if not np.isfinite(mu):
                continue
            pmf = total_pmf_discretized(float(mu), tp)
            k = np.arange(pmf.lo, pmf.lo + len(pmf.probs))
            po, pu = pmf.probs[k > L].sum(), pmf.probs[k < L].sum()
            out[i] = po / (po + pu)
    return out


def fmt(v, nd=3):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{nd}f}"


def md(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    df, _ = load()
    weights = blend(df)
    preds = ["open", "close", "naive", *BASE, *(f"{m}_anch" for m in ANCH)]
    sc = df[df.season.isin(SCORE_SEASONS)].copy()
    sc = sc.dropna(subset=[f"{m}_{t}" for m in BASE for t in "mt"]).reset_index(drop=True)
    n_games = len(sc)
    L = ["# Market-anchored model and totals dispersion backtest (research)\n",
         f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/anchor_backtest.py` "
         f"(OOF from `anchor_oof.py`). Scored games: {n_games:,} from {SCORE_SEASONS[0]}-{SCORE_SEASONS[-1]} with an "
         "opening line (AusSportsBetting: Pinnacle to Feb 2018, bet365 after), the nflverse closing line and every "
         "model's walk-forward prediction. 2025 (holdout) and 2026 were not read. Pre-registered tests and "
         "settings are in the script docstrings; Bonferroni over 5 primary tests (99% intervals).\n",
         "Models: `ridge_v3` = production default (T = kickoff - 24h); `ridge_v3_pace` = + pace / play volume / "
         "pass rate / total SD; `ridge_v3_resid` = predicts result minus opening line; `ridge_v2_open` = honest at "
         "open (T = kickoff - 6 days, no weather); `*_anch` = opening line + w x (model - opening line), w tuned "
         "on earlier seasons only. `open` / `close` = the market numbers themselves.\n"]

    # accuracy + dispersion
    acc = []
    for p in preds:
        row = {"predictor": p}
        for t, y in (("m", "margin"), ("t", "total")):
            e = sc[y] - sc[f"{p}_{t}"]
            row[f"MAE {y}"] = e.abs().mean()
            row[f"bias {y}"] = e.mean()
            x = sc[f"{p}_{t}"]
            row[f"SD pred {y}"] = x.std()
            row[f"slope {y}"] = np.polyfit(x, sc[y], 1)[0]
        acc.append(row)
    acc = pd.DataFrame(acc)
    L += ["## Accuracy and spread of predictions\n",
          "Slope = OLS slope of the actual result on the prediction: 1.0 means the predictions spread out the right "
          f"amount, above 1 means too compressed. Actual totals SD = {sc.total.std():.2f}, actual margin SD = "
          f"{sc.margin.std():.2f}.\n", md(acc), ""]

    # primary tests
    prim = []
    for name, a, b_, y in (("P1 anchored margin", "ridge_v3_anch_m", "ridge_v3_m", "margin"),
                           ("P2 anchored total", "ridge_v3_anch_t", "ridge_v3_t", "total"),
                           ("P3 pace total", "ridge_v3_pace_t", "ridge_v3_t", "total")):
        v = ((sc[y] - sc[a]).abs() - (sc[y] - sc[b_]).abs()).to_numpy()
        m, lo, hi, p = ci(sc, v, 0.99)
        prim.append({"test": name, "n": len(v), "estimate": m, "99% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "one-sided boot p": p, "passes": "yes" if hi < 0 else "no"})
    for name, t in (("P4 open-bet CLV spreads", "m"), ("P5 open-bet CLV totals", "t")):
        d = bets(sc, f"ridge_v2_open_anch_{t}", t, "open", EDGE_PRIMARY)
        m, lo, hi, p = ci(d, d.clv.to_numpy(), 0.99)
        prim.append({"test": name, "n": len(d), "estimate": m, "99% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "one-sided boot p": p, "passes": "yes" if lo > 0 else "no"})
    L += ["## Primary tests (pre-registered)\n",
          "P1-P3: change in absolute error, points per game (negative = better). P4-P5: mean closing-line value in "
          "points of bets at the opening number (positive = the line moved our way).\n", md(pd.DataFrame(prim)), ""]

    # betting at open
    rows = []
    for p in ["naive", *BASE, *(f"{m}_anch" for m in ANCH)]:
        for t, lab in (("m", "spread"), ("t", "total")):
            for thr in (0.0, 1.0, 2.0):
                d = bets(sc, f"{p}_{t}", t, "open", thr)
                rows.append({"predictor": p, "market": lab, "edge >=": thr, **bet_summary(d, True)})
    L += ["## Betting at the opening number, graded at -110 and against the close\n",
          "CLV pts = how far the closing number moved in the bet's favour (positive = beat the close). "
          "Note: ridge_v3 / ridge_v3_pace / ridge_v3_resid use information up to 24 h before kickoff, which is not "
          "known when the line opens, so their open-bet results are optimistic; ridge_v2_open is the honest one. "
          "`naive` (control, added after the first look) bets toward the league-average margin / total, so it shows "
          "how much CLV comes just from opening lines drifting back toward the middle.\n",
          md(pd.DataFrame(rows), 2), ""]

    # by book era: Pinnacle opens (2016-2017) vs bet365 opens (2018-2024), honest model + control
    rows = []
    for era, ss in (("Pinnacle 2016-17", [2016, 2017]), ("bet365 2018-24", list(range(2018, 2025)))):
        x = sc[sc.season.isin(ss)]
        for p in ("naive", "ridge_v2_open", "ridge_v3"):
            for t, lab in (("m", "spread"), ("t", "total")):
                d = bets(x, f"{p}_{t}", t, "open", EDGE_PRIMARY)
                rows.append({"era": era, "predictor": p, "market": lab, **bet_summary(d, True)})
    L += ["## Open-bet results by source of the opening line (edge >= 1)\n", md(pd.DataFrame(rows), 2), ""]

    # betting at close
    rows = []
    for p in [*BASE, *(f"{m}_anch" for m in ANCH)]:
        for t, lab in (("m", "spread"), ("t", "total")):
            for thr in (0.0, 1.0, 2.0):
                d = bets(sc, f"{p}_{t}", t, "close", thr)
                rows.append({"predictor": p, "market": lab, "edge >=": thr, **bet_summary(d, False)})
    L += ["## Betting at the closing number (the old test), -110\n", "Break-even is 52.4%.\n",
          md(pd.DataFrame(rows), 2), ""]

    # per season, honest open model + ridge_v3_anch
    rows = []
    for s in SCORE_SEASONS:
        x = sc[sc.season == s]
        r = {"season": int(s)}
        for p, t in (("ridge_v2_open_anch", "m"), ("ridge_v2_open", "m"), ("ridge_v2_open", "t"),
                     ("ridge_v3_anch", "m"), ("ridge_v3_anch", "t")):
            d = bets(x, f"{p}_{t}", t, "open", EDGE_PRIMARY)
            r[f"{p} {'spr' if t == 'm' else 'tot'} CLV"] = d.clv.mean()
            r[f"{p} {'spr' if t == 'm' else 'tot'} win%"] = 100 * (d.res > 0).sum() / max((d.res != 0).sum(), 1)
            r[f"{p} {'spr' if t == 'm' else 'tot'} n"] = len(d)
        rows.append(r)
    L += ["## By season (bets at open, edge >= 1)\n", md(pd.DataFrame(rows).astype({"season": str}), 2), ""]

    # weights
    wt = weights.pivot_table(index="season", columns=["model", "target"], values="w")
    wt.columns = [f"{a} {b}" for a, b in wt.columns]
    L += ["## Blend weights w (share of the model's disagreement with the opening line kept)\n",
          md(wt.reset_index().astype({"season": str}), 2), ""]

    # totals calibration
    rows, rel = [], []
    for p in ("ridge_v3", "ridge_v3_pace", "ridge_v3_resid", "ridge_v2_open", "ridge_v3_anch", "ridge_v2_open_anch"):
        po = p_over(df, sc, p)
        ok = po.notna() & (sc.total != sc.close_t)
        y = (sc.total > sc.close_t).astype(float)[ok]
        q = po[ok].clip(1e-6, 1 - 1e-6)
        brier = float(((q - y) ** 2).mean())
        ll = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
        rows.append({"predictor": p, "games": int(ok.sum()), "SD of P(over)": q.std(), "Brier": brier,
                     "Brier (0.5)": float(((0.5 - y) ** 2).mean()), "logloss": ll, "logloss (0.5)": float(np.log(2)),
                     "slope y~P(over)": np.polyfit(q, y, 1)[0]})
        for lo_, hi_ in ((0, .4), (.4, .45), (.45, .5), (.5, .55), (.55, .6), (.6, 1.01)):
            b = (q >= lo_) & (q < hi_)
            if b.sum():
                rel.append({"predictor": p, "P(over) bin": f"{lo_:.2f}-{min(hi_, 1):.2f}", "games": int(b.sum()),
                            "mean P(over)": q[b].mean(), "actual over%": 100 * y[b].mean()})
    L += ["## Totals pricing calibration (Student-t, as used for pricing)\n",
          "P(over) at the closing total. A useful model beats the 0.5 coin on Brier/logloss and has slope near 1 "
          "(slope < 1 = over-confident).\n", md(pd.DataFrame(rows)), "", md(pd.DataFrame(rel)), ""]

    # sigma check
    rows = []
    for p in ("ridge_v3", "ridge_v3_pace", "ridge_v3_resid", "ridge_v3_anch", "close"):
        e = sc.total - sc[f"{p}_t"]
        r_ = (df[df.season < 2024].total - df[df.season < 2024][f"{p}_t"]).dropna()
        tp = fit_total_t(r_.to_numpy()) if len(r_) > 200 else None
        rows.append({"predictor": p, "RMSE total": float(np.sqrt((e ** 2).mean())),
                     "t scale (fit pre-2024)": tp.scale if tp else np.nan, "t df": tp.df if tp else np.nan,
                     "80% interval coverage": float(np.mean(np.abs(e) <= 1.2816 * np.sqrt((e ** 2).mean())))})
    L += ["## Totals sigma check\n", md(pd.DataFrame(rows)), ""]
    L.append(f"\nRuntime {time.time() - t0:.0f}s.\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
