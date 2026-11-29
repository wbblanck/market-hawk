"""nflverse depth charts: who the starters and backups are, per team and week, with a point-in-time rule.

Source: ``depth_charts_<season>.parquet`` (nflverse, CC-BY 4.0). Two formats exist:

* **weekly** (2001-2024): one chart per (season, week, team), no publication time. NFL clubs publish the game-week
  chart during the week, so the chart for week W is taken as known before the week-W game (``available_at_utc``
  is NaT and ``fmt`` is "weekly"). This is an assumption, not a timestamp: a chart can already reflect an injury
  that happened after the previous game, which is what we want, but it was not audited per row.
* **timestamped** (2026 onward; ESPN-sourced): every snapshot carries ``dt`` (UTC). The chart known at time T is
  the latest snapshot with ``dt < T``. No ``week`` column.

2025 is the locked holdout and is never downloaded.

Normalised panel ``depth_charts.parquet`` (``data/raw/nflverse_ext/``, gitignored):

================  =============================================================================
season, week      week is NaN for timestamped rows
team              nflverse team abbreviation
gsis_id           player id
side              "off", "def" or "st"
depth_position    the chart slot (LT, WR, RCB, QB, ...)
rank              1 = starter, 2 = first backup, ...
group             position group (same groups as ``nflverse_snaps.POSITION_GROUPS``)
available_at_utc  snapshot time (timestamped format) or NaT (weekly format)
fmt               "weekly" or "timestamped"
================  =============================================================================

Main helpers: ``chart_for_games`` (the chart rows a game would have seen), ``qb_depth`` (QB1/QB2 per game side,
for the backup-QB rating) and ``season_groups`` (one position group per player-season, used to label players in
the participation snaps panel).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nfl_market.holdout import holdout_seasons

DEPTH_URL = "https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{season}.parquet"
PLAYERS_URL = "https://github.com/nflverse/nflverse-data/releases/download/players/players.parquet"
FIRST_DEPTH_SEASON = 2001
DEPTH_PANEL = "depth_charts.parquet"
PLAYERS_PANEL = "players.parquet"

# chart slot -> position group. Offense and defense slots are mapped separately (some labels repeat).
OFF_SLOTS: dict[str, str] = {
    "QB": "QB", "LT": "OL", "LG": "OL", "C": "OL", "RG": "OL", "RT": "OL", "T": "OL", "G": "OL", "OL": "OL", "OC": "OL",
    "WR": "WR", "WR1": "WR", "WR2": "WR", "WR3": "WR", "SWR": "WR", "LWR": "WR", "RWR": "WR",
    "TE": "TE", "TED": "TE",
    "RB": "RB", "HB": "RB", "H-B": "RB", "FB": "RB", "F": "RB",
}
DEF_SLOTS: dict[str, str] = {
    "DE": "EDGE", "LE": "EDGE", "RE": "EDGE", "LDE": "EDGE", "RDE": "EDGE", "END": "EDGE", "EDGE": "EDGE",
    "RUSH": "EDGE", "OLB": "EDGE", "LOLB": "EDGE", "ROLB": "EDGE", "JLB": "EDGE", "J": "EDGE",
    "DT": "IDL", "NT": "IDL", "LDT": "IDL", "RDT": "IDL", "DL": "IDL", "UT": "IDL", "N": "IDL", "LOT": "IDL",
    "ROT": "IDL",
    "MLB": "LB", "ILB": "LB", "LB": "LB", "SLB": "LB", "WLB": "LB", "WILL": "LB", "MIKE": "LB", "SAM": "LB",
    "LILB": "LB", "RILB": "LB", "MILB": "LB", "MOLB": "LB", "BLB": "LB",
    "CB": "CB", "LCB": "CB", "RCB": "CB", "NCB": "CB", "NB": "CB", "NKL": "CB", "NICKE": "CB", "NDB": "CB", "DB": "CB",
    "S": "S", "SS": "S", "FS": "S", "RS": "S",
}
# nflverse players.parquet fallbacks for players with no chart entry in a season
NGS_GROUPS = {"CB": "CB", "SLOT_CB": "CB", "SAFETY": "S", "HIGH_SAFETY": "S", "EDGE": "EDGE",
              "INTERIOR_LINE": "IDL", "MLB": "LB", "OLB": "LB", "QB": "QB", "WR": "WR", "TE": "TE", "RB": "RB",
              "FB": "RB", "C": "OL", "G": "OL", "T": "OL"}
PLAYER_POS_GROUPS = {"QB": "QB", "WR": "WR", "TE": "TE", "RB": "RB", "FB": "RB", "OT": "OL", "T": "OL", "G": "OL",
                     "C": "OL", "OL": "OL", "DE": "EDGE", "OLB": "EDGE", "DT": "IDL", "NT": "IDL", "DL": "IDL",
                     "LB": "LB", "ILB": "LB", "MLB": "LB", "CB": "CB", "SAF": "S", "S": "S", "FS": "S", "SS": "S",
                     "DB": "CB"}


def _side_from_formation(f: pd.Series) -> np.ndarray:
    f = f.fillna("").astype(str)
    return np.where(f.str.contains("Special", case=False), "st",
                    np.where(f.str.contains("Defense|Base|D$|Nickel|Dime", case=False, regex=True), "def", "off"))


def normalize(raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """Either nflverse format -> the normalised panel columns."""
    if "dt" in raw.columns:  # timestamped format (2026 on)
        side = _side_from_formation(raw["pos_grp"])
        out = pd.DataFrame({"season": int(season), "week": np.nan, "team": raw["team"].astype(str),
                            "gsis_id": raw["gsis_id"], "side": side,
                            "depth_position": raw["pos_abb"].astype(str).str.strip(),
                            "rank": pd.to_numeric(raw["pos_rank"], errors="coerce"),
                            "available_at_utc": pd.to_datetime(raw["dt"], utc=True, errors="coerce"),
                            "fmt": "timestamped"})
    else:
        side = np.select([raw["formation"].eq("Offense"), raw["formation"].eq("Defense")], ["off", "def"], "st")
        out = pd.DataFrame({"season": int(season), "week": pd.to_numeric(raw["week"], errors="coerce"),
                            "team": raw["club_code"].astype(str), "gsis_id": raw["gsis_id"], "side": side,
                            "depth_position": raw["depth_position"].astype(str).str.strip(),
                            "rank": pd.to_numeric(raw["depth_team"], errors="coerce"),
                            "available_at_utc": pd.NaT, "fmt": "weekly"})
        out["available_at_utc"] = pd.to_datetime(out["available_at_utc"], utc=True)
    grp = np.where(out["side"] == "off", out["depth_position"].map(OFF_SLOTS),
                   np.where(out["side"] == "def", out["depth_position"].map(DEF_SLOTS), None))
    out["group"] = pd.Series(grp, index=out.index).fillna("OTHER")
    out = out[out["gsis_id"].fillna("").ne("") & out["rank"].notna()]
    out["rank"] = out["rank"].astype(int)
    return out.reset_index(drop=True)


def _fetch(url: str, path: Path) -> None:
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def download(last_season: int, out_dir: str | Path | None = None, refresh_seasons: tuple[int, ...] = (),
             first_season: int = FIRST_DEPTH_SEASON) -> Path:
    """Build or update ``depth_charts.parquet`` (and the ``players.parquet`` position fallback)."""
    import httpx

    from nfl_market.data.nflverse_ext import EXT_DIR

    out = Path(out_dir or EXT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / DEPTH_PANEL
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["season"])
    keep = old[~old["season"].isin(set(refresh_seasons))]
    have = set(keep["season"].astype(int))
    frames, banned = [keep], holdout_seasons()
    for s in range(first_season, last_season + 1):
        if s in banned or s in have:
            continue
        raw = out / f"depth_{s}.parquet"
        try:
            _fetch(DEPTH_URL.format(season=s), raw)
        except httpx.HTTPError as exc:
            print(f"depth charts {s}: {exc}")
            continue
        frames.append(normalize(pd.read_parquet(raw), s))
        raw.unlink()
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if df["season"].astype(int).isin(banned).any():
        raise AssertionError("holdout season in depth charts panel")
    df.to_parquet(path, index=False)
    if not (out / PLAYERS_PANEL).exists() or refresh_seasons:
        raw = out / "players_raw.parquet"
        _fetch(PLAYERS_URL, raw)
        p = pd.read_parquet(raw, columns=["gsis_id", "display_name", "position", "ngs_position"])
        p.to_parquet(out / PLAYERS_PANEL, index=False)
        raw.unlink()
    return path


def load_depth(out_dir: str | Path | None = None) -> pd.DataFrame:
    from nfl_market.data.nflverse_ext import EXT_DIR

    p = Path(out_dir or EXT_DIR) / DEPTH_PANEL
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `python -m nfl_market.data.nflverse_depth`")
    df = pd.read_parquet(p)
    if df["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in depth charts panel")
    return df


def load_players(out_dir: str | Path | None = None) -> pd.DataFrame | None:
    from nfl_market.data.nflverse_ext import EXT_DIR

    p = Path(out_dir or EXT_DIR) / PLAYERS_PANEL
    return pd.read_parquet(p) if p.exists() else None


def season_groups(depth: pd.DataFrame, players: pd.DataFrame | None = None) -> pd.DataFrame:
    """(season, gsis_id) -> group: the player's most frequent chart group that season (offense/defense slots),
    else nflverse players.parquet (NGS position, then listed position). A label, not a timed fact: a player's
    position group is treated as known for the whole season."""
    d = depth[(depth["side"] != "st") & (depth["group"] != "OTHER")]
    g = (d.groupby(["season", "gsis_id", "group"]).size().rename("n").reset_index()
         .sort_values(["n", "group"], ascending=[False, True]).drop_duplicates(["season", "gsis_id"]))
    g = g[["season", "gsis_id", "group"]]
    if players is not None and len(players):
        fb = players[["gsis_id"]].copy()
        fb["group"] = players["ngs_position"].map(NGS_GROUPS).fillna(players["position"].map(PLAYER_POS_GROUPS))
        fb = fb.dropna(subset=["group"]).drop_duplicates("gsis_id")
        g.attrs["fallback"] = dict(zip(fb["gsis_id"], fb["group"]))
    return g


def group_lookup(groups: pd.DataFrame):
    """Function (season array, gsis array) -> group array using ``season_groups`` output (OTHER if unknown)."""
    key = dict(zip(zip(groups["season"].astype(int), groups["gsis_id"]), groups["group"]))
    fb = groups.attrs.get("fallback", {})

    def f(seasons, ids):
        return np.array([key.get((int(s), i)) or fb.get(i) or "OTHER" for s, i in zip(seasons, ids)], dtype=object)

    return f


def chart_for_games(depth: pd.DataFrame, games: pd.DataFrame, side_col: str) -> pd.DataFrame:
    """Chart rows each game's ``side_col`` team ("home_team"/"away_team") would have seen before T.

    Weekly format: the chart for the game's (season, week, team). Timestamped format: the latest snapshot for the
    team with ``available_at_utc < T`` (T = ``prediction_time_utc`` if present, else kickoff - 24h).
    Returns the chart rows with the game's ``game_id`` attached.
    """
    from nfl_market.models.folds import prediction_time

    g = games[["game_id", "season", "week", side_col]].rename(columns={side_col: "team"}).copy()
    g["T"] = pd.to_datetime(prediction_time(games), utc=True).astype("datetime64[ns, UTC]").to_numpy()
    out = []
    wk = depth[depth["fmt"] == "weekly"]
    if len(wk):
        out.append(g.merge(wk.drop(columns=["available_at_utc"]), on=["season", "week", "team"]).drop(columns="T"))
    ts = depth[depth["fmt"] == "timestamped"]
    if len(ts):
        ts = ts.assign(available_at_utc=ts["available_at_utc"].astype("datetime64[ns, UTC]"))
        snaps = ts[["season", "team", "available_at_utc"]].drop_duplicates().sort_values("available_at_utc")
        gg = g[g["season"].isin(ts["season"].unique())].sort_values("T")
        pick = pd.merge_asof(gg, snaps.rename(columns={"available_at_utc": "snap"}), left_on="T", right_on="snap",
                             by=["season", "team"], allow_exact_matches=False, direction="backward")
        pick = pick.dropna(subset=["snap"])
        rows = pick.merge(ts.drop(columns=["week"]), left_on=["season", "team", "snap"],
                          right_on=["season", "team", "available_at_utc"]).drop(columns=["T", "snap"])
        out.append(rows)
    if not out:
        return pd.DataFrame(columns=["game_id", "season", "week", "team", *depth.columns.difference(
            ["season", "week", "team"])])
    return pd.concat(out, ignore_index=True)


def qb_depth(depth: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per game: ``home_qb1``, ``home_qb2``, ``away_qb1``, ``away_qb2`` (gsis ids from the point-in-time
    chart; NaN where the chart is missing), plus ``home_chart_fmt`` / ``away_chart_fmt``."""
    res = games[["game_id"]].copy()
    for side in ("home", "away"):
        c = chart_for_games(depth, games, f"{side}_team")
        q = c[(c["side"] == "off") & (c["depth_position"] == "QB")].sort_values(["game_id", "rank", "gsis_id"])
        q = q.drop_duplicates(["game_id", "gsis_id"])
        q["k"] = q.groupby("game_id").cumcount() + 1
        wide = q[q["k"] <= 2].pivot(index="game_id", columns="k", values="gsis_id")
        wide = wide.reindex(columns=[1, 2])
        wide.columns = [f"{side}_qb1", f"{side}_qb2"]
        fmt = q.drop_duplicates("game_id").set_index("game_id")["fmt"].rename(f"{side}_chart_fmt")
        res = res.join(wide, on="game_id").join(fmt, on="game_id")
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download nflverse depth charts (holdout season skipped)")
    ap.add_argument("--last-season", type=int, default=2024)
    ap.add_argument("--first-season", type=int, default=FIRST_DEPTH_SEASON)
    ap.add_argument("--refresh", type=int, nargs="*", default=[])
    a = ap.parse_args()
    print(download(a.last_season, refresh_seasons=tuple(a.refresh), first_season=a.first_season))
