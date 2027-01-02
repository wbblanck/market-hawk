"""How many 2026 games had a Pinnacle spread and total posted by Tuesday noon ET of game week (research only, 2026-12-31).

Runs in GitHub Actions (the Pinnacle history is encrypted). Writes counts plus, for late games, the game id and the time
the line first appeared; no line, price or limit (vendor terms, public repo). "Tuesday" is the last Tuesday 12:00 ET
before kickoff. "Posted" = a main line existed at or before that time; "offered" = one was also live at that moment.

    python scripts/experiments/open_timing_2026.py --ticks <jsonl.gz> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import open_lines_test as ol
from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.holdout import is_holdout
from nfl_market.markets.ticks import main_line_at, open_time, orient

ET = "America/New_York"


def tuesday_noon(ko: pd.Timestamp) -> pd.Timestamp:
    local = ko.tz_convert(ET).tz_localize(None)
    t = local.normalize() - pd.Timedelta(days=(local.weekday() - 1) % 7) + pd.Timedelta(hours=12)
    if t >= local:
        t -= pd.Timedelta(days=7)
    return t.tz_localize(ET).tz_convert("UTC")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw = ol.load_ticks(a.ticks)
    raw = raw[~is_holdout(raw["game_id"])]
    assert (raw["season"] == 2026).all()
    games = load_games()
    flag, info = ol.orientation(raw, load_nflverse_lines())
    print("orientation", info)
    if not info["passes"]:
        return 3
    g = games[(games.season == 2026) & games.game_type.eq("REG") & games.week.le(16)].set_index("game_id")
    ticks = {gid: r for gid, r in raw.groupby("game_id")}
    res = {"games_in_schedule": int(len(g)), "games_with_history": int(sum(x in ticks for x in g.index)),
           "no_history": sorted(x for x in g.index if x not in ticks)}
    for mk in ("spread", "total"):
        posted, offered, late, weeks = 0, 0, [], {}
        for gid, row in g.iterrows():
            if gid not in ticks:
                continue
            t = orient(ticks[gid], handicap_is_p1=flag)
            tue = tuesday_noon(row["kickoff_utc"])
            op = open_time(t, mk)
            ok = op is not None and op <= tue
            posted += ok
            offered += main_line_at(t, mk, tue) is not None
            w = weeks.setdefault(int(row["week"]), [0, 0])
            w[0] += ok
            w[1] += 1
            if not ok:
                late.append({"game_id": gid, "week": int(row["week"]),
                             "first_posted_et": None if op is None else op.tz_convert(ET).strftime("%a %b %d %H:%M"),
                             "kickoff_et": row["kickoff_utc"].tz_convert(ET).strftime("%a %b %d %H:%M"),
                             "hours_after_tuesday_noon": None if op is None else round((op - tue).total_seconds() / 3600, 1)})
        res[mk] = {"posted_by_tue_noon": int(posted), "offered_at_tue_noon": int(offered), "by_week": weeks, "late": late}
        print(mk, "posted", posted, "offered", offered, "late", len(late))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "open_timing_2026.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
