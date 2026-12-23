"""The refresh must survive DraftKings taking one side off the board (it did on 2026-12-23, Panthers at Steelers under)."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = ROOT / "data" / "raw" / "nflverse_games.csv"


def event(home, away, date):
    def two(a, b, la, lb, oa="-110", ob="-110"):
        return {a: {"close": {"line": la, "odds": oa}}, b: {"close": {"line": lb, "odds": ob}}}
    return {"date": date, "status": {"type": {"name": "STATUS_SCHEDULED"}}, "competitions": [{
        "competitors": [{"homeAway": "home", "team": {"abbreviation": home}}, {"homeAway": "away", "team": {"abbreviation": away}}],
        "odds": [{"pointSpread": two("home", "away", "+3", "-3"), "total": two("over", "under", "o42.5", "u42.5"),
                  "moneyline": two("home", "away", None, None, "+130", "-150")}]}]}


@pytest.mark.skipif(not SCHEDULE.exists(), reason="nflverse schedule not downloaded")
def test_off_the_board_sides_do_not_stop_the_load(tmp_path):
    ok = event("PHI", "HOU", "2026-12-25T01:15Z")
    no_total, no_ml = event("PIT", "CAR", "2026-12-27T18:00Z"), event("BAL", "CLE", "2026-12-27T18:00Z")
    no_total["competitions"][0]["odds"][0]["total"]["under"]["close"]["odds"] = "OFF"
    no_ml["competitions"][0]["odds"][0]["moneyline"]["home"]["close"]["odds"] = "OFF"
    src, db = tmp_path / "espn.json", tmp_path / "q.duckdb"
    src.write_text(json.dumps({"events": copy.deepcopy([ok, no_total, no_ml])}))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "load_espn_odds.py"), str(src), str(db)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "LEFT OUT 2026_16_CAR_PIT" in out.stdout
    with duckdb.connect(str(db), read_only=True) as con:
        n = dict(con.execute("select event_id, count(*) from quote_snapshots group by 1").fetchall())
    assert n == {"2026_16_HOU_PHI": 6, "2026_16_CLE_BAL": 4}
