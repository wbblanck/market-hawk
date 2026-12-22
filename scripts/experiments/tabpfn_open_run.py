"""tabpfn_open: TabPFN totals and margins for 2026 using only what was known six days before each kickoff
(docs/methodology/preregistration_tabpfn_open.md). Model numbers only, no odds; 2025 never read.

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/tabpfn_open_run.py 1 2 3   # weeks -> data/processed/tabpfn_open_wk<W>.parquet
    python scripts/experiments/tabpfn_open_run.py collect                                     # -> docs/results/experiments/tabpfn_open_2026.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import pandas as pd

from nfl_market.data.games import load_games
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import season_folds, week_origins
from nfl_market.models.ridge_model import ridge_v2
from nfl_market.models.runner import _blank_outcomes
from nfl_market.models.tabpfn_model import TabPFNModel

LEAD = pd.Timedelta(days=6)
P = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "results" / "experiments" / "tabpfn_open_2026.csv"


def main(weeks: list[int]) -> None:
    g = load_games()
    g = g[(g.season < 2026) | g.home_score.notna()].reset_index(drop=True)
    assert not is_holdout(g["game_id"]).any()
    g["prediction_time_utc"] = g["kickoff_utc"] - LEAD
    by_id = g.set_index("game_id", drop=False)
    m = TabPFNModel("tabpfn_open")
    m.features = ridge_v2().features  # no weather six days out
    for o in week_origins(g, season_folds(g, [2026])[0]):
        if int(o.week) not in weeks:
            continue
        t0 = time.time()
        train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
        test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
        assert train["label_available_at_utc"].max() < test["prediction_time_utc"].min()
        p = m.fit(train).predict(test)
        p.assign(week=int(o.week), train_end_utc=o.train_end_utc)[
            ["game_id", "week", "pred_margin", "pred_total", "train_end_utc"]].to_parquet(P / f"tabpfn_open_wk{int(o.week)}.parquet", index=False)
        print(f"week {o.week}: train {len(train)} test {len(test)} {time.time() - t0:.0f}s", flush=True)


def collect() -> None:
    a = pd.concat([pd.read_parquet(f) for f in P.glob("tabpfn_open_wk*.parquet")]).sort_values(["week", "game_id"])
    assert not a.game_id.duplicated().any()
    a.assign(pred_margin=a.pred_margin.round(3), pred_total=a.pred_total.round(3)).to_csv(OUT, index=False)
    print(a.groupby("week").size().to_dict(), len(a))


if __name__ == "__main__":
    collect() if sys.argv[1:] == ["collect"] else main([int(x) for x in sys.argv[1:]])
