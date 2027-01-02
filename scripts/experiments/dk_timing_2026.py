"""Which 2026 games our own odds captures show with a DraftKings spread / total before Tuesday noon ET (counts only).

The captures are snapshots at irregular times from late November on, so this is a LOWER bound: a game with no snapshot
before Tuesday noon is unknown, not unposted. Runs in GitHub Actions (captures are encrypted); writes counts and capture
times only.

    python scripts/experiments/dk_timing_2026.py --captures dec/captures --out <dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from nfl_market.data.games import load_games
from nfl_market.integrations.event_mapping import team_code
from open_timing_2026 import ET, tuesday_noon


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, files = [], 0
    for f in sorted(Path(a.captures).rglob("*.jsonl.gz")):
        files += 1
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["table"] == "market_snapshots":
                    r = rec["row"]
                    rows.append({k: r.get(k) for k in ("captured_at_utc", "venue", "provider", "market", "kickoff_utc",
                                                       "home_team", "line")})
    q = pd.DataFrame(rows)
    books = sorted(q.venue.dropna().astype(str).str.lower().unique())
    print("files", files, "rows", len(q), "books", books, "markets", sorted(q.market.dropna().astype(str).unique()))
    q["captured"] = pd.to_datetime(q.captured_at_utc, utc=True, format="ISO8601")
    q["kickoff"] = pd.to_datetime(q.kickoff_utc, utc=True, format="ISO8601")
    q["home"] = q.home_team.map(lambda x: team_code(x) or x)
    dk = q[q.venue.astype(str).str.lower().str.replace(" ", "").str.contains("draftkings") & q.line.notna()]
    games = load_games()
    g = games[(games.season == 2026) & games.game_type.eq("REG") & games.week.le(16)]
    res = {"files": files, "books": books, "weeks": {}}
    for wk, group in g.groupby("week"):
        w = {"games": int(len(group)), "spread": 0, "total": 0, "captures_tue_to_tue_noon": []}
        for row in group.itertuples():
            tue = tuesday_noon(row.kickoff_utc)
            same = dk[(dk.home == row.home_team) & ((dk.kickoff - row.kickoff_utc).abs() <= pd.Timedelta(hours=36))
                      & (dk.captured <= tue)]
            for mk in ("spread", "total"):
                w[mk] += bool(same.market.astype(str).str.lower().str.startswith(mk).any())
        tue = tuesday_noon(group.kickoff_utc.min())
        near = q.captured[(q.captured <= tue) & (q.captured > tue - pd.Timedelta(days=7))]
        w["captures_tue_to_tue_noon"] = sorted({t.tz_convert(ET).strftime("%a %b %d %H:%M") for t in near.dt.floor("h")})
        res["weeks"][int(wk)] = w
        print(wk, w["games"], w["spread"], w["total"], len(w["captures_tue_to_tue_noon"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "dk_timing_2026.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
