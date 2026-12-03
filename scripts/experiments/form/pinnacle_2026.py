"""Forward test against Pinnacle's 2026 open and close (runs in GitHub Actions only: the tick file is encrypted).

Does a rating's gap to Pinnacle's opening line predict the open-to-close move, and does its gap to the close predict
the result? Aggregate statistics only: no single game's line, price or limit leaves the runner (vendor terms; the repo
is public).

    python scripts/experiments/form/pinnacle_2026.py --ticks dec/ticks.jsonl.gz --out out/form_pinnacle_2026.json

Needs ``data/processed/form_forward_2026_preds.parquet`` from ``forward_2026.py`` (frozen schemes, ratings as of
kickoff - 24h) and the nflverse schedule.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from market_tests import ols_cluster  # noqa: E402
from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402
from nfl_market.markets.ticks import close_at, main_line_at, open_time, orient  # noqa: E402
from open_lines_test import load_ticks, orientation  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-week", type=int, default=0, help="only games from this week on (forward test: 13)")
    a = ap.parse_args()
    games = load_games()
    games = games[games["season"] == 2026].set_index("game_id")
    raw = load_ticks(a.ticks)
    lines = load_nflverse_lines()
    flag, ori = orientation(raw, lines)
    prev_end = {}
    g = games.reset_index()
    for (wk,), d in g.groupby(["week"]):
        prev_end[wk] = d["kickoff_utc"].max()
    rows = []
    for gid, r in raw.groupby("game_id"):
        if gid not in games.index:
            continue
        ko = games.loc[gid, "kickoff_utc"]
        tk = orient(r, handicap_is_p1=flag)
        op, cl = open_time(tk, "spread"), close_at(tk, "spread", ko)
        if op is None or cl.board is None:
            continue
        ob = main_line_at(tk, "spread", op)
        if ob is None:
            continue
        wk = int(games.loc[gid, "week"])
        clean = (wk - 1) in prev_end and op > prev_end[wk - 1] + pd.Timedelta(hours=4)
        rows.append({"game_id": gid, "week": wk, "open": -ob.line, "close": -cl.board.line,
                     "open_hours_before": (ko - op).total_seconds() / 3600, "open_after_prev_week": bool(clean)})
    pin = pd.DataFrame(rows)
    P = pd.read_parquet(ROOT / "data" / "processed" / "form_forward_2026_preds.parquet")
    wide = P.pivot_table(index="game_id", columns="scheme", values="pred")
    res_df = P.drop_duplicates("game_id").set_index("game_id")[["margin"]]
    d = pin.set_index("game_id").join(wide).join(res_df).dropna(subset=["margin"])
    d = d[d["week"] >= a.min_week]
    d["cl"] = d["week"].astype(str)
    out = {"orientation": ori, "n_games": int(len(d)), "n_clean_open": int(d["open_after_prev_week"].sum()),
           "median_open_hours_before": float(d["open_hours_before"].median()),
           "pinnacle_close_rmse": float(np.sqrt(((d["margin"] - d["close"]) ** 2).mean())), "schemes": {}}
    if d["margin"].notna().sum() < 30:
        Path(a.out).write_text(json.dumps(out, indent=1))
        return
    names = [c for c in wide.columns]
    for c in names:
        o = {}
        for lab, m in (("all", np.ones(len(d), bool)), ("open_after_prev_week", d["open_after_prev_week"].to_numpy())):
            dd = d[m]
            if len(dd) < 30:
                continue
            b, se = ols_cluster((dd["close"] - dd["open"]).to_numpy(), (dd[c] - dd["open"]).to_numpy(), dd["cl"])
            b2, se2 = ols_cluster((dd["margin"] - dd["close"]).to_numpy(), (dd[c] - dd["close"]).to_numpy(), dd["cl"])
            o[lab] = {"n": int(len(dd)),
                      "move_slope": {"coef": float(b[1]), "se": float(se[1])},
                      "result_slope": {"coef": float(b2[1]), "se": float(se2[1])}}
        if "S0 season to date" in d and c != "S0 season to date":
            gap = d[c] - d["S0 season to date"]
            for lab, m in (("all", np.ones(len(d), bool)), ("open_after_prev_week", d["open_after_prev_week"].to_numpy())):
                dd, gg = d[m], gap[m]
                if len(dd) < 30:
                    continue
                b, se = ols_cluster((dd["close"] - dd["open"]).to_numpy(),
                                    np.column_stack([gg, dd["S0 season to date"] - dd["open"]]), dd["cl"])
                o.setdefault(lab, {})["gap_move"] = {"gap_coef": float(b[1]), "gap_se": float(se[1]),
                                                     "season_coef": float(b[2]), "season_se": float(se[2])}
                b, se = ols_cluster((dd["margin"] - dd["close"]).to_numpy(),
                                    np.column_stack([gg, dd["S0 season to date"] - dd["close"]]), dd["cl"])
                o[lab]["gap_result"] = {"gap_coef": float(b[1]), "gap_se": float(se[1])}
        out["schemes"][c] = o
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
