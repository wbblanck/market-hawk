"""Straight-up winner picking and moneyline profit for every tracked model (research only, 2026-12-10, requested by Will).

The model picks the team it predicts to win (pred_margin > 0 -> home, < 0 -> away). Baseline = always pick the market favorite
(the nflverse closing spread's favorite). Moneyline bet = 1 unit flat on the model's pick at the nflverse home/away moneyline
(close-like, capture time unknown, NOT our verified close); a tied game is a push. 2025 is never read.
Periods: 2021-24 pooled (1,139 games) and 2026 weeks 1-13 (193 games). 95% ranges bootstrap whole season-weeks.

    python scripts/experiments/winner_picking_gen.py step3 && python scripts/experiments/winner_picking_gen.py variants
    python scripts/experiments/winner_picking.py   # -> docs/results/winner_picking.md, winner_picking.csv, charts
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from by_year_table import BL, COMBOS, COMBOS_W
from nfl_market.data.games import _read_raw, load_games

P = ROOT / "data" / "processed"
P26 = Path("/mnt/project-files/market-hawk/predictions_2026")
OUT = ROOT / "docs" / "results"
COLS = ["game_id", "model_id", "pred_margin"]
PERIODS = {"p2124": "2021-24 pooled", "y2026": "2026 weeks 1-13"}
B = 2000


def dec_payout(ml: np.ndarray) -> np.ndarray:
    """Profit on a winning 1-unit American-odds bet."""
    ml = np.asarray(ml, float)
    return np.where(ml > 0, ml / 100.0, 100.0 / np.abs(ml))


def load_pred_margins() -> tuple[pd.DataFrame, dict]:
    old = [pd.read_parquet(P / f"wp_{k}.parquet") for k in ("step3", "variants")]
    tab = pd.read_parquet(P / "tabpfn_oof.parquet")
    tab = tab[tab.model_id == "tabpfn_v2"]
    wk = [pd.read_parquet(f) for f in sorted((ROOT / "docs/results/experiments/tabpfn_weekly").glob("tabpfn_weekly_*.parquet"))]
    new = [pd.read_parquet(f) for f in sorted(P26.glob("*.parquet"))]
    p = pd.concat([*old, tab, *wk, *new], ignore_index=True)
    p = p[p.season.isin([2021, 2022, 2023, 2024, 2026])][COLS + ["season"]].drop_duplicates(["game_id", "model_id"])
    W = {k: x.set_index("game_id")["pred_margin"] for k, x in p.groupby("model_id")}
    missing = {}
    for k, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        if all(x in W for x in parts):
            W[k] = pd.concat([W[x] for x in parts], axis=1).mean(axis=1, skipna=False)   # equal-weight mean, needs every part
        else:
            missing[k] = [x for x in parts if x not in W]
    return W, missing


def games_frame() -> pd.DataFrame:
    g = load_games()
    g = g[g.season.isin([2021, 2022, 2023, 2024, 2026]) & g.home_score.notna()][["game_id", "season", "week", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "home_moneyline", "away_moneyline"]]
    d = g.merge(raw, on="game_id").dropna(subset=["spread_line", "home_moneyline", "away_moneyline"])
    d["margin"] = d.home_score - d.away_score
    d["fav_home"] = d.spread_line > 0                        # nflverse: positive spread_line = home favored
    d["ml_fav_home"] = d.home_moneyline < d.away_moneyline
    assert 2025 not in set(d.season)
    return d.reset_index(drop=True)


def picks(d: pd.DataFrame, pm: pd.Series) -> pd.DataFrame:
    """Per-game pick results for one model (rows with no usable pick are dropped)."""
    x = d.set_index("game_id").join(pm.rename("pm"), how="inner").dropna(subset=["pm"]).reset_index()
    x = x[x.pm != 0]
    x["pick_home"] = x.pm > 0
    x["tie"] = x.margin == 0
    x["win"] = np.where(x.tie, np.nan, np.where(x.pick_home, x.margin > 0, x.margin < 0))
    ml = np.where(x.pick_home, x.home_moneyline, x.away_moneyline)
    x["profit"] = np.where(x.tie, 0.0, np.where(x.win == 1, dec_payout(ml), -1.0))
    x["disagree"] = x.pick_home != x.fav_home
    return x


def boot(x: pd.DataFrame, f, B=B, seed=0):
    """95% interval of f(frame) bootstrapping season-weeks."""
    key = (x.season.astype(str) + "-" + x.week.astype(str)).to_numpy()
    u, inv = np.unique(key, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))])
        vals.append(f(x.iloc[idx]))
    return np.nanpercentile(vals, [2.5, 97.5])


def su(x): v = x[~x.tie]; return 100 * v.win.mean() if len(v) else np.nan
def roi(x): return 100 * x.profit.mean() if len(x) else np.nan


def summarize(d: pd.DataFrame, W: dict) -> pd.DataFrame:
    rows = []
    for per, label in PERIODS.items():
        sel = d[(d.season >= 2021) & (d.season <= 2024)] if per == "p2124" else d[d.season == 2026]
        for m, pm in W.items():
            x = picks(sel, pm)
            if len(x) < 0.9 * len(sel):
                continue
            dis = x[x.disagree]
            dv = dis[~dis.tie]
            r = dict(model=m, period=per, games=len(x), correct=int(x.win.sum()), wrong=int((x.win == 0).sum()), ties=int(x.tie.sum()),
                     su_pct=su(x), su_lo=boot(x, su)[0], su_hi=boot(x, su)[1],
                     roi_all=roi(x), roi_all_lo=boot(x, roi)[0], roi_all_hi=boot(x, roi)[1],
                     n_dis=len(dis), dis_w=int(dis.win.sum()), dis_l=int((dis.win == 0).sum()), dis_pct=su(dis) if len(dis) else np.nan,
                     roi_dis=roi(dis) if len(dis) else np.nan,
                     roi_dis_lo=boot(dis, roi)[0] if len(dis) > 5 else np.nan, roi_dis_hi=boot(dis, roi)[1] if len(dis) > 5 else np.nan,
                     units_all=x.profit.sum(), units_dis=dis.profit.sum(), n_home=int(x.pick_home.sum()))
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    d = games_frame()
    W, missing = load_pred_margins()
    print("missing combo parts:", missing)
    fav_pm = d.set_index("game_id").spread_line
    W["favorite (spread)"] = fav_pm
    W["favorite (moneyline)"] = d.set_index("game_id").apply(lambda r: 1.0 if r.ml_fav_home else -1.0, axis=1)
    W["always home"] = pd.Series(1.0, index=d.game_id)
    R = summarize(d, W)
    R.to_csv(OUT / "winner_picking.csv", index=False)
    print(R[R.period == "p2124"][["model", "games", "su_pct", "roi_all", "n_dis", "dis_pct", "roi_dis"]].round(1).to_string(index=False))
    print(R[R.period == "y2026"][["model", "games", "su_pct", "roi_all", "n_dis", "dis_pct", "roi_dis"]].round(1).to_string(index=False))
    print("spread fav != ML fav games (2021-24, 2026):", int((d[d.season <= 2024].fav_home != d[d.season <= 2024].ml_fav_home).sum()),
          int((d[d.season == 2026].fav_home != d[d.season == 2026].ml_fav_home).sum()))


if __name__ == "__main__":
    main()
