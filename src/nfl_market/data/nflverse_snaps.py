"""Who played: per player-game snap counts from nflverse play-by-play participation (2016 onward).

Source: ``pbp_participation_<season>.parquet`` (nflverse, CC-BY 4.0; NGS-sourced 2016-2022, FTN 2023 on). Each
scrimmage play lists the 11 offensive and 11 defensive players by gsis id. Pro Football Reference snap counts
(nflverse ``snap_counts``) are NOT used: PFR's terms forbid using their data for machine learning.

Panel ``player_snaps.parquet`` (under ``data/raw/nflverse_ext/``, gitignored), one row per
(game_id, team, gsis_id, unit):

==============  ==================================================================================
game_id         nflverse game id (``2023_01_ARI_WAS``)
season          season
team            the player's team (posteam for offense, defteam for defense)
unit            "off" or "def"
gsis_id         player id
group           position group (QB, OL, WR, TE, RB, EDGE, IDL, LB, CB, S or OTHER; from the season's depth charts)
snaps           scrimmage plays the player was on the field for
team_snaps      the team's scrimmage plays on that unit in the game
==============  ==================================================================================

Scrimmage plays = rows with 11 + 11 listed players and an offensive formation (special-teams plays carry none).
From 2023 the positions are listed too; then plays with a kicker, punter or long snapper are also dropped.
Positions are not listed before 2023, so ``group`` comes from the depth charts
(``nflverse_depth.season_groups``), with nflverse players.parquet as the fallback.

Holdout seasons (2025) are never downloaded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nfl_market.holdout import holdout_seasons

PARTICIPATION_URL = ("https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/"
                     "pbp_participation_{season}.parquet")
FIRST_PARTICIPATION_SEASON = 2016
SNAPS_PANEL = "player_snaps.parquet"
PART_COLUMNS = ["nflverse_game_id", "possession_team", "offense_formation", "offense_players", "defense_players",
                "offense_positions", "defense_positions", "n_offense", "n_defense"]
SPECIALISTS = {"K", "P", "LS"}



def _scrimmage(p: pd.DataFrame) -> pd.DataFrame:
    p = p[(p["n_offense"] == 11) & (p["n_defense"] == 11)]
    p = p[p["offense_players"].fillna("").ne("") & p["defense_players"].fillna("").ne("")]
    p = p[p["offense_formation"].fillna("").ne("")]
    if "offense_positions" in p.columns:
        opos = p["offense_positions"].fillna("").str.split(";")
        dpos = p["defense_positions"].fillna("").str.split(";")
        no_spec = opos.map(lambda x: not SPECIALISTS.intersection(x)) & dpos.map(lambda x: not SPECIALISTS.intersection(x))
        p = p[no_spec]
    return p


def reduce_participation(part: pd.DataFrame, games: pd.DataFrame, season: int) -> pd.DataFrame:
    """One season of participation -> player-game snaps (``group`` left as OTHER; see ``label_groups``).
    ``games``: nflverse game_id, home_team, away_team."""
    p = _scrimmage(part).copy()
    p = p.merge(games[["game_id", "home_team", "away_team"]], left_on="nflverse_game_id", right_on="game_id")
    p["defteam"] = np.where(p["possession_team"] == p["home_team"], p["away_team"], p["home_team"])
    frames = []
    for unit, team_col, pl in (("off", "possession_team", "offense_players"), ("def", "defteam", "defense_players")):
        e = pd.DataFrame({"game_id": p["game_id"].to_numpy(), "team": p[team_col].to_numpy(),
                          "gsis_id": p[pl].str.split(";").to_numpy()}).explode("gsis_id", ignore_index=True)
        e = e[e["gsis_id"].fillna("").ne("")]
        team_snaps = p.groupby(["game_id", team_col]).size().rename("team_snaps").reset_index() \
            .rename(columns={team_col: "team"})
        out = e.groupby(["game_id", "team", "gsis_id"]).size().rename("snaps").reset_index() \
            .merge(team_snaps, on=["game_id", "team"])
        out["unit"] = unit
        frames.append(out)
    out = pd.concat(frames, ignore_index=True)
    out["group"] = "OTHER"
    out["season"] = int(season)
    return out[["game_id", "season", "team", "unit", "gsis_id", "group", "snaps", "team_snaps"]]


def label_groups(snaps: pd.DataFrame, depth: pd.DataFrame, players: pd.DataFrame | None) -> pd.DataFrame:
    """Fill ``group`` from the season's depth charts (fallback nflverse players.parquet)."""
    from nfl_market.data.nflverse_depth import group_lookup, season_groups

    f = group_lookup(season_groups(depth, players))
    snaps = snaps.copy()
    snaps["group"] = f(snaps["season"].to_numpy(), snaps["gsis_id"].to_numpy())
    return snaps


def download(last_season: int, out_dir: str | Path | None = None, refresh_seasons: tuple[int, ...] = ()) -> Path:
    """Build or update ``player_snaps.parquet`` for 2016..last_season (holdout seasons skipped)."""
    import httpx

    from nfl_market.data.games import _read_raw
    from nfl_market.data.nflverse_ext import EXT_DIR

    out = Path(out_dir or EXT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / SNAPS_PANEL
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["season"])
    keep = old[~old["season"].isin(set(refresh_seasons))]
    have = set(keep["season"].astype(int))
    games = _read_raw(None)
    frames = [keep]
    banned = holdout_seasons()
    for s in range(FIRST_PARTICIPATION_SEASON, last_season + 1):
        if s in banned or s in have:
            continue
        raw = out / f"participation_{s}.parquet"
        try:
            with httpx.stream("GET", PARTICIPATION_URL.format(season=s), follow_redirects=True, timeout=300) as r:
                r.raise_for_status()
                with open(raw, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        except httpx.HTTPError as exc:  # recent seasons can lag behind the play-by-play release
            print(f"participation {s}: {exc}")
            continue
        import pyarrow.parquet as pq

        names = set(pq.read_schema(raw).names)
        part = pd.read_parquet(raw, columns=[c for c in PART_COLUMNS if c in names])
        raw.unlink()
        frames.append(reduce_participation(part, games[games["season"] == s], s))
        print(f"participation {s}: {frames[-1]['game_id'].nunique()} games", flush=True)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if df["season"].astype(int).isin(banned).any():
        raise AssertionError("holdout season in player snaps panel")
    from nfl_market.data.nflverse_depth import load_depth, load_players

    df = label_groups(df, load_depth(out), load_players(out))
    df.to_parquet(path, index=False)
    return path


def load_snaps(out_dir: str | Path | None = None) -> pd.DataFrame:
    from nfl_market.data.nflverse_ext import EXT_DIR

    p = Path(out_dir or EXT_DIR) / SNAPS_PANEL
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `python -m nfl_market.data.nflverse_snaps`")
    df = pd.read_parquet(p)
    if df["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in player snaps panel")
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download nflverse participation and build the player snaps panel")
    ap.add_argument("--last-season", type=int, default=2024)
    ap.add_argument("--refresh", type=int, nargs="*", default=[])
    a = ap.parse_args()
    print(download(a.last_season, refresh_seasons=tuple(a.refresh)))  # needs depth charts first (nflverse_depth)
