"""Backup-QB rating: does rating an out starter's replacement by his own record beat the generic -0.15?

Will asked 2026-11-29 (SEA at SF, Purdy out, Mac Jones starting). Pre-registered before the first scored run:

* Candidate ``ridge_v3_bq`` = ``ridge_v3`` except, when ``qb_out`` = 1, ``qb_epa`` is the backup's own EPA per
  dropback over his last 16 games played (any team) before T, shrunk toward replacement level:
  ``(epa_sum + 200 * -0.15) / (dropbacks + 200)``. Same 16-game window and 200 pseudo-dropbacks as the starter
  rating, so no new constants.
* The backup is the first QB on the point-in-time depth chart (``data.nflverse_depth.qb_depth``: QB1, then QB2)
  who is not the out starter. No chart -> replacement level, as now. Weekly charts (2001-2024) sometimes lag, so
  this is approximate.
* Walk-forward 2015-2024 on the step-3 fold table, paired game bootstrap vs ``ridge_v3`` on all games and on
  games where a starter was out. 2025 (holdout) is never read. Weather inputs are recorded weather for both.

    python scripts/experiments/backup_qb_backtest.py [--seasons 2015-2024] [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from nfl_market.data.games import load_games
from nfl_market.data.nflverse_depth import load_depth, qb_depth
from nfl_market.features.external import QB_GAMES, QB_PSEUDO, QB_REPLACEMENT, _fr
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import prediction_time, to_ns
from nfl_market.models.ridge_model import WeatherRidge, ridge_v3
from nfl_market.models.runner import metrics_table, paired_bootstrap, run_walkforward

OUT_MD = ROOT / "docs" / "results" / "experiments" / "backup_qb_backtest.md"
OUT_PRED = ROOT / "data" / "processed" / "backup_qb_oof_predictions.parquet"
QB_TABLE: pd.DataFrame | None = None  # game_id -> home/away qb1/qb2 (point-in-time chart)
STATS: dict = {"out": 0, "rated": 0}
OUT_GAMES: set = set()  # games where a side's expected starter was out


def backup_rating(players: dict, pid, t_ns: int) -> tuple[float, float]:
    """(shrunk EPA/dropback, dropbacks used) for ``pid`` over his last QB_GAMES games labelled before t."""
    pl = players.get(pid)
    n = e = 0.0
    if pl is not None:
        m = int(np.searchsorted(pl[0], t_ns, side="left"))
        j = max(m - QB_GAMES, 0)
        n, e = pl[1][m] - pl[1][j], pl[2][m] - pl[2][j]
    return (e + QB_PSEUDO * QB_REPLACEMENT) / (n + QB_PSEUDO), n


class BackupQBRidge(WeatherRidge):
    def __init__(self, model_id: str = "ridge_v3_bq"):
        super().__init__(model_id)

    def _all_features(self, hist, rows):
        X = super()._all_features(hist, rows)
        ext = self._ext
        T = to_ns(prediction_time(rows))
        qt = QB_TABLE.set_index("game_id").reindex(rows["game_id"].to_numpy())
        for side in ("home", "away"):
            out = (X[f"{side}_qb_out"] == 1).to_numpy()
            if not out.any():
                continue
            frs = _fr(rows, side)
            vals = X[f"{side}_qb_epa"].to_numpy(float).copy()
            q1, q2 = qt[f"{side}_qb1"].to_numpy(), qt[f"{side}_qb2"].to_numpy()
            for i in np.flatnonzero(out):
                st = ext.starters.get(frs[i])
                k = int(np.searchsorted(st[0], T[i], side="left")) if st is not None else 0
                starter = st[1][k - 1] if k > 0 else None
                cand = [p for p in (q1[i], q2[i]) if isinstance(p, str) and p and p != starter]
                STATS["out"] += 1
                OUT_GAMES.add(rows["game_id"].iloc[i])
                if cand:
                    vals[i], _ = backup_rating(ext.players, cand[0], int(T[i]))
                    STATS["rated"] += 1
            X[f"{side}_qb_epa"] = vals
        return X


def md(df: pd.DataFrame, nd: int = 4) -> str:
    cols = list(df.columns)
    f = lambda v: f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    global QB_TABLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2015-2024")
    ap.add_argument("--bootstrap", type=int, default=2000)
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
    preds = run_walkforward(games, [ridge_v3(), BackupQBRidge()], seasons, verbose=True)
    preds.attrs = {}
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_PRED, index=False)

    pooled = metrics_table(preds, games, by=("model_id",))
    changed = OUT_GAMES & set(preds.game_id)
    boots = []
    for metric in ("abs_margin", "abs_total", "logloss_win"):
        boots.append(paired_bootstrap(preds, games, "ridge_v3_bq", "ridge_v3", metric, B=args.bootstrap))
        sub = preds[preds.game_id.isin(changed)]
        boots.append({**paired_bootstrap(sub, games, "ridge_v3_bq", "ridge_v3", metric, B=args.bootstrap),
                      "metric": f"{metric} (games with a starter out)"})
    boots = pd.DataFrame(boots)
    lines = [
        "# Backup-QB rating backtest", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/backup_qb_backtest.py`."
        f" Runtime {time.time() - t0:.0f}s. Test seasons {seasons[0]}-{seasons[-1]}, step-3 fold table (weekly rolling"
        " origin, T = kickoff - 24h). 2025 (holdout) was not read.", "",
        "\n\n".join(__doc__.split("\n\n")[1:3]), "",
        f"Starter-out game sides seen while fitting and predicting: {STATS['out']}; rated from the backup's own record:"
        f" {STATS['rated']}. Test games with a starter out: {len(changed)}.", "",
        "## Pooled accuracy", "", md(pooled.reset_index() if "model_id" not in pooled.columns else pooled), "",
        "## Paired bootstrap (candidate minus ridge_v3; negative = candidate better)", "", md(boots), "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
