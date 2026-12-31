"""Grade every model's 2026 picks against Pinnacle's OPENING line (descriptive; research only, 2026-12-31).

Runs in GitHub Actions (the Pinnacle history is encrypted; the passphrase lives only there). Aggregates only: no single
game's line or price is written (vendor terms, public repo). Opening line = the first main line Pinnacle offered in the
OddsPapi change log (ticks.open_time / main_line_at, the rule used in 20261130-open-lines-01). Also graded on the
Pinnacle close (kickoff - 15 min) for the same games. Pick = the model's side of the line; pushes dropped; ROI at flat -110.

    python scripts/experiments/open_grade_2026_preds.py ...        # builds the predictions CSV (local)
    python scripts/experiments/open_grade_2026.py --ticks <jsonl.gz> --preds <csv> --out <dir>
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
from nfl_market.markets.ticks import close_at, main_line_at, open_time, orient
from open_timing_2026 import tuesday_noon

TARGET = {"spread": "pred_margin", "total": "pred_total"}


def wed_noon_between(start, end) -> bool:
    if pd.isna(start) or pd.isna(end) or end <= start:
        return False
    t = start.tz_convert("America/New_York")
    w = t.normalize() + pd.Timedelta(days=(2 - t.weekday()) % 7, hours=12)
    if w <= t:
        w += pd.Timedelta(days=7)
    return bool(w <= end)


def lines(raw: pd.DataFrame, games: pd.DataFrame, flag: bool, at: str = "open") -> pd.DataFrame:
    rows = []
    g = games.set_index("game_id")
    for gid, r in raw.groupby("game_id"):
        if gid not in g.index or pd.isna(g.loc[gid, "home_score"]):
            continue
        ko = g.loc[gid, "kickoff_utc"]
        t = orient(r, handicap_is_p1=flag)
        rec = {"game_id": gid, "week": int(g.loc[gid, "week"]), "game_type": g.loc[gid, "game_type"],
               "margin": g.loc[gid, "home_score"] - g.loc[gid, "away_score"], "total": g.loc[gid, "home_score"] + g.loc[gid, "away_score"],
               "kickoff": ko}
        for mk in ("spread", "total"):
            op = open_time(t, mk)
            if at == "tuesday":     # the main line live at Tuesday 12:00 ET, reported under the "open" columns
                ob = main_line_at(t, mk, tuesday_noon(ko))
            else:
                ob = main_line_at(t, mk, op) if op is not None else None
            cb = close_at(t, mk, ko).board
            rec[f"{mk}_open"] = (-ob.line if mk == "spread" else ob.line) if ob else np.nan     # spread as expected home margin
            rec[f"{mk}_close"] = (-cb.line if mk == "spread" else cb.line) if cb else np.nan
            rec[f"{mk}_open_utc"] = op
        rows.append(rec)
    return pd.DataFrame(rows).set_index("game_id")


def grade(d: pd.DataFrame, pred: pd.Series, mk: str, line: str) -> tuple[int, int, int]:
    actual = d["margin"] if mk == "spread" else d["total"]
    edge, res = pred.reindex(d.index) - d[line], actual - d[line]
    ok = edge.notna() & res.notna() & edge.ne(0)
    win = (np.sign(edge[ok]) == np.sign(res[ok]))
    push = res[ok].eq(0)
    return int((win & ~push).sum()), int((~win & ~push).sum()), int(push.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="open_grade_2026")
    ap.add_argument("--at", choices=("open", "tuesday"), default="open")
    a = ap.parse_args()
    raw = ol.load_ticks(a.ticks)
    raw = raw[~is_holdout(raw["game_id"])]
    assert (raw["season"] == 2026).all()
    games = load_games()
    flag, info = ol.orientation(raw, load_nflverse_lines())
    print("orientation", info)
    if not info["passes"]:
        return 3
    d = lines(raw, games, flag, a.at)
    d = d[d.game_type.eq("REG")]
    p = pd.read_csv(a.preds)
    p["made_utc"] = pd.to_datetime(p["made_utc"], utc=True)
    made = p.groupby("game_id").made_utc.max()
    d = d[d.index.isin(p.game_id)]
    d["made_utc"] = made.reindex(d.index)
    d["hrs_pred_before_ko"] = (d.kickoff - d.made_utc).dt.total_seconds() / 3600
    chk = {}
    for mk in ("spread", "total"):
        chk[mk] = {"games_with_open": int(d[f"{mk}_open"].notna().sum()), "games_with_close": int(d[f"{mk}_close"].notna().sum()),
                   "prediction_before_open": int((d.made_utc < d[f"{mk}_open_utc"]).sum()),
                   "median_open_hrs_before_ko": float(((d.kickoff - d[f"{mk}_open_utc"]).dt.total_seconds() / 3600).median()),
                   "median_pred_hrs_before_ko": float(d.hrs_pred_before_ko.median()),
                   "open_equals_close_pct": float(100 * (d[f"{mk}_open"] == d[f"{mk}_close"]).mean()),
                   "mean_abs_open_to_close_move": float((d[f"{mk}_open"] - d[f"{mk}_close"]).abs().mean()),
                   # a Wednesday noon ET in (open, prediction] means results were added that the open did not yet have
                   "wed_noon_between_open_and_prediction": int(sum(wed_noon_between(o, t) for o, t in zip(d[f"{mk}_open_utc"], d.made_utc)))}
    print("checks", json.dumps(chk, default=float))
    out = []
    for m, x in p.groupby("model_id"):
        x = x.drop_duplicates("game_id").set_index("game_id")
        for mk in ("spread", "total"):
            pred = x[TARGET[mk]]
            dd = d[d.index.isin(pred.dropna().index)]
            if len(dd) < 100:
                continue
            row = {"model": m, "market": mk}
            for tag, ln in (("open", f"{mk}_open"), ("close", f"{mk}_close")):
                w, l, ps = grade(dd.dropna(subset=[ln]), pred, mk, ln)
                row[f"{tag}_W"], row[f"{tag}_L"], row[f"{tag}_P"] = w, l, ps
            wk = {}
            for wkn, g in dd.groupby("week"):
                w, l, ps = grade(g.dropna(subset=[f"{mk}_open"]), pred, mk, f"{mk}_open")
                wk[int(wkn)] = [w, l]
            row["by_week_open"] = wk
            out.append(row)
    res = {"checks": chk, "games": int(len(d)), "weeks": sorted(map(int, d.week.unique())), "rows": out,
           "orientation": info}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.name}.json").write_text(json.dumps(res, default=float, indent=1))
    t = pd.DataFrame(out)
    t["open_pct"] = 100 * t.open_W / (t.open_W + t.open_L)
    print(t.drop(columns="by_week_open").sort_values(["market", "open_pct"], ascending=[True, False]).round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
