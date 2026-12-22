"""Score TabPFN over/unders against Pinnacle's line history (docs/methodology/preregistration_tabpfn_open.md, 20261222-tabpfn-open-01).

Lines, closes, CLV and the naive control come unchanged from open_lines_test.py. Runs in GitHub Actions; prints aggregates only.

    python scripts/experiments/open_lines_tabpfn.py --ticks out/oddspapi/pinnacle_ticks_2026.jsonl.gz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import open_lines_test as ol
from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.holdout import is_holdout
from nfl_market.markets.ticks import orient

E = ROOT / "docs" / "results" / "experiments"
TESTS = (  # id, model, lead, predictions
    ("P1", "tabpfn_open", pd.Timedelta(days=6), E / "tabpfn_open_2026.csv"),
    ("P2", "tabpfn_v2_wk", pd.Timedelta(hours=24), E / "tabpfn_wk_2026_wk1_13.csv"),
)


def score(raw, games, flag, lead, preds: dict[str, pd.DataFrame], ids: set[str]) -> pd.DataFrame:
    played = games[(games.season == 2026) & games.home_score.notna()].set_index("game_id")
    naive = ol.naive_predictions(games, played["kickoff_utc"] - lead)
    old, ol.OPEN_LEAD = ol.OPEN_LEAD, lead
    try:
        rows = []
        for gid, r in raw.groupby("game_id"):
            if gid not in played.index or gid not in ids:
                continue
            g = played.loc[gid]
            p = {k: v.loc[gid] for k, v in preds.items()} | {"naive": naive.loc[gid]}
            rows += [{"game_id": gid, "week": int(g["week"]), **x} for x in ol.game_rows(orient(r, handicap_is_p1=flag), g["kickoff_utc"], p)]
    finally:
        ol.OPEN_LEAD = old
    return pd.DataFrame(rows)


def record(d: pd.DataFrame, games: pd.DataFrame, market: str) -> tuple[str, float]:
    y = games.set_index("game_id").reindex(d.game_id)
    actual = ((y.home_score - y.away_score) if market == "spread" else (y.home_score + y.away_score)).to_numpy()
    line = d.bet_line.to_numpy()
    res = (np.sign(actual + line) if market == "spread" else np.sign(actual - line)) * np.where(d.selection.isin(["home", "over"]), 1, -1)
    pnl = np.where(res > 0, d.price - 1, np.where(res < 0, -1.0, 0.0))
    return f"{int((res > 0).sum())}-{int((res < 0).sum())}-{int((res == 0).sum())}", 100 * float(pnl.mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticks", required=True)
    a = ap.parse_args(argv)
    raw = ol.load_ticks(a.ticks)
    raw = raw[~is_holdout(raw["game_id"])]
    assert (raw["season"] == 2026).all()
    games = load_games()
    flag, info = ol.orientation(raw, load_nflverse_lines())
    print("orientation", info)
    if not info["passes"]:
        return 3
    ridge = ol.ridge_v2_open_predictions(games)
    res, tab = [], []
    for tid, model, lead, csv in TESTS:
        p = pd.read_csv(csv).set_index("game_id")
        extra = {"ridge_v2_open": ridge} if tid == "P1" else {}
        df = score(raw, games, flag, lead, {model: p} | extra, set(p.index))
        bets = df[df["bet"].fillna(False).astype(bool)].copy()
        # family_test reads the model under the name ridge_v2_open; only the label is changed here
        fam = bets[bets.predictor.isin([model, "naive"])].assign(predictor=lambda x: x.predictor.replace({model: "ridge_v2_open"}))
        r = ol.family_test(fam, "total") | {"id": tid, "model": model, "games": int(df.game_id.nunique()), "weeks": f"{df.week.min()}-{df.week.max()}"}
        res.append(r)
        for (mk, who), d in bets.groupby(["market", "predictor"]):
            wl, roi = record(d, games, mk)
            tab.append({"test": tid, "market": mk, "predictor": who, "bets": len(d), "W-L-P": wl, "ROI %": roi, "line CLV": d.line_clv.mean(),
                        "beat close %": 100 * (d.line_clv > 0).mean(), "worse %": 100 * (d.line_clv < 0).mean(), "CLV-EV %": 100 * d.clv_ev.mean(),
                        "hours before": d.hours_before.median(), "median limit": d.limit_at_bet.median()})
    ol.holm(res)
    print("\nRESULTS_JSON", json.dumps(res, default=float))
    print("\n" + ol.md(pd.DataFrame(tab)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
