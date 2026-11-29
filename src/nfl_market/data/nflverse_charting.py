"""nflverse play-by-play joined to nflverse participation charting, reduced to one slim play panel.

Exploratory (2026-11-29, ``scripts/experiments/matchup_backtest.py``). Not used by any production model.

Sources (GitHub releases of nflverse-data):

* play-by-play ``play_by_play_<season>.parquet``: EPA, pass/rush, dropback, run location and gap
* participation ``pbp_participation_<season>.parquet``: ``defense_man_zone_type`` and
  ``defense_coverage_type``. Coverage tags exist from 2018. 2018-2022 come from NFL Next Gen Stats
  (about 70% of dropbacks tagged); 2023 on come from FTN charting (nearly every dropback, more coverage
  labels such as COMBO and COVER_9). The source change is a known break in the series.

Licence: nflverse CC-BY 4.0; participation fields charted by FTN (2023 on) are CC-BY-SA 4.0.
Free run-blocking scheme tags (zone/gap/power/counter) do not exist in nflverse; ``run_location``
(left/middle/right) and ``run_gap`` (end/tackle/guard) are the closest free proxy: they describe where the
ball went, not how it was blocked.

Holdout seasons (2025) are never downloaded. Raw files are deleted after reduction; the panel is
``data/raw/nflverse_ext/charting_plays.parquet`` (gitignored).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nfl_market.data.nflverse_ext import EXT_DIR, PBP_URL, _fetch
from nfl_market.holdout import holdout_seasons

PART_URL = ("https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/"
            "pbp_participation_{season}.parquet")
FIRST_CHARTING_SEASON = 2018
CHARTING_PANEL = "charting_plays.parquet"
PBP_COLS = ["game_id", "play_id", "season", "week", "posteam", "defteam", "pass", "rush", "qb_dropback", "epa",
            "run_location", "run_gap"]
OPEN_MIDDLE = ("COVER_2", "2_MAN", "COVER_4", "COVER_6")     # two deep safeties: middle of field open
CLOSED_MIDDLE = ("COVER_0", "COVER_1", "COVER_3")           # one or no deep safety: middle closed


def reduce_season(pbp: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    p = pbp[pbp["posteam"].notna() & pbp["epa"].notna() & ((pbp["pass"] == 1) | (pbp["rush"] == 1))].copy()
    part = part.rename(columns={"nflverse_game_id": "game_id"})[
        ["game_id", "play_id", "defense_man_zone_type", "defense_coverage_type"]]
    p = p.merge(part, on=["game_id", "play_id"], how="left")
    mz = p["defense_man_zone_type"].replace("", None)
    p["cov_man"] = mz.map({"MAN_COVERAGE": 1.0, "ZONE_COVERAGE": 0.0})
    ct = p["defense_coverage_type"].replace("", None)
    p["cov_open"] = ct.map({**{c: 1.0 for c in OPEN_MIDDLE}, **{c: 0.0 for c in CLOSED_MIDDLE}})
    dropback = p["qb_dropback"] == 1
    p.loc[~dropback, ["cov_man", "cov_open"]] = float("nan")
    designed_run = (p["rush"] == 1) & ~dropback
    gap = p["run_gap"].where(designed_run)
    loc = p["run_location"].where(designed_run)
    # outside = end runs; inside = middle, guard or tackle
    p["run_out"] = (gap == "end").astype(float).where(designed_run & (loc.notna() | gap.notna()))
    p["is_dropback"] = dropback.astype(float)
    p["is_run"] = designed_run.astype(float)
    keep = ["game_id", "play_id", "season", "week", "posteam", "defteam", "epa", "is_dropback", "is_run",
            "cov_man", "cov_open", "run_out"]
    return p[keep]


def download(last_season: int = 2024, out_dir: str | Path = EXT_DIR) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    banned = holdout_seasons()
    frames = []
    for s in range(FIRST_CHARTING_SEASON, last_season + 1):
        if s in banned:
            continue
        raw_p, raw_c = out / f"cpbp_{s}.parquet", out / f"cpart_{s}.parquet"
        _fetch(PBP_URL.format(season=s), raw_p)
        _fetch(PART_URL.format(season=s), raw_c)
        frames.append(reduce_season(pd.read_parquet(raw_p, columns=PBP_COLS), pd.read_parquet(raw_c)))
        raw_p.unlink()
        raw_c.unlink()
        print(s, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True)
    if df["season"].astype(int).isin(banned).any():
        raise AssertionError("holdout season in charting panel")
    df.to_parquet(out / CHARTING_PANEL, index=False)
    return out / CHARTING_PANEL


def load_charting(out_dir: str | Path = EXT_DIR) -> pd.DataFrame:
    path = Path(out_dir) / CHARTING_PANEL
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m nfl_market.data.nflverse_charting`")
    df = pd.read_parquet(path)
    if df["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in charting panel")
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--last-season", type=int, default=2024)
    print(download(ap.parse_args().last_season))
