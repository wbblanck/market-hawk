"""Commit-before-kickoff predictions for the open-lines forward test (20261130-open-lines-01).

Writes ridge_v2_open (frozen; T = kickoff - 6 days) predictions for every 2026 game kicking off in the next
``--days`` days as a plain CSV (model numbers only, no odds) and prints its sha256. The workflow commits the file
to the ``market-data`` branch; the GitHub server push time proves it existed before kickoff.

    python scripts/predict_open_week.py --out out/predictions
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from open_lines_test import ridge_v2_open_predictions

from nfl_market.data.games import load_games


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out/predictions")
    ap.add_argument("--days", type=float, default=8)
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    games = load_games()
    p = ridge_v2_open_predictions(games).reset_index()
    ko = games.set_index("game_id")["kickoff_utc"]
    p["kickoff_utc"] = p["game_id"].map(ko)
    p = p[(p["kickoff_utc"] > now) & (p["kickoff_utc"] <= now + pd.Timedelta(days=a.days))]
    if p.empty:
        print("no games in the window")
        return 0
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    p = p.assign(model_id="ridge_v2_open", code_commit=commit, written_at_utc=now.isoformat())
    cols = ["game_id", "kickoff_utc", "prediction_time_utc", "pred_margin", "pred_total", "model_id", "code_commit",
            "written_at_utc"]
    out = Path(a.out) / f"ridge_v2_open_{now:%Y%m%dT%H%M%SZ}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    p[cols].sort_values("kickoff_utc").to_csv(out, index=False, float_format="%.3f")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out} ({len(p)} games) sha256 {digest}")
    (out.parent / "LATEST_SHA256").write_text(f"{out.name} {digest}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
