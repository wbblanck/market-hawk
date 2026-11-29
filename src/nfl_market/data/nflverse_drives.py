"""nflverse play-by-play reduced to a team-game panel for special-teams and drive features (exploratory).

Source: nflverse ``play_by_play_<season>.parquet`` (CC-BY 4.0; attribution in ``docs/data_sources/nflverse.md``),
1999 onward. Holdout seasons (2025) are never downloaded. Raw files are reduced on download and deleted; only
``data/raw/nflverse_ext/team_game_drives.parquet`` (gitignored) is kept, with sha256s in ``drives_manifest.json``.

One row per (game_id, team), offence counts from plays where the team has the ball and defence counts from
plays where it defends. Definitions (fixed before the first scored run, 2026-11-29):

* ``st_epa_for`` / ``st_epa_against``: sum of nflverse EPA on kickoff, punt, field-goal and extra-point plays
  (``play_type``). nflverse EPA is from the ``posteam`` side; for kickoffs ``posteam`` is the receiving team, for
  punts and kicks the kicking team. ``st_epa_for`` sums EPA where the team is ``posteam``, ``st_epa_against``
  where it is ``defteam``; net special-teams value = for - against. ``st_plays`` counts those plays.
* ``plays`` / ``explosive``: pass or rush plays with non-missing EPA (same base as ``nflverse_ext``); explosive =
  pass gaining >= 20 yards or rush gaining >= 10 yards.
* ``td_att`` / ``td_conv``: third-down plays (``down == 3``) with ``third_down_converted`` or
  ``third_down_failed`` set; conv = converted.
* ``drives`` / ``drive_pts``: drives are nflverse ``fixed_drive`` within a game, owned by the drive's most
  common ``posteam``; all drives count (end-of-half drives included). Points = the owner's score change over the
  drive's plays (``posteam_score_post - posteam_score`` where the owner has the ball), so touchdowns include the
  try and points scored by the other team (returns, safeties) are not credited to the drive.

The live-season leakage rules of ``nflverse_ext`` apply: panels describe completed games and features use them
only through ``label_available_at_utc < T`` (``nfl_market.features.drives``). nflverse line columns in the
play-by-play are never read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_market.data.nflverse_ext import (
    EXT_DIR,
    FIRST_PBP_SEASON,
    PBP_URL,
    _fetch,
    _seasons,
)
from nfl_market.holdout import holdout_seasons

DRIVE_PANEL = "team_game_drives.parquet"
ST_TYPES = ("kickoff", "punt", "field_goal", "extra_point")
PASS_EXPLOSIVE, RUSH_EXPLOSIVE = 20, 10
PBP_COLUMNS = ["game_id", "season", "posteam", "defteam", "play_type", "pass", "rush", "epa", "yards_gained",
               "down", "third_down_converted", "third_down_failed", "fixed_drive", "posteam_score",
               "posteam_score_post"]
SUMS = ("st_epa_for", "st_epa_against", "st_plays", "plays", "explosive", "td_att", "td_conv", "drives",
        "drive_pts")


def reduce_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    """One season of play-by-play -> one row per (game_id, team) with offence ``*_off`` / defence ``*_def`` sums."""
    p = pbp[pbp["posteam"].notna() & pbp["defteam"].notna()].copy()
    season = int(p["season"].iloc[0]) if len(p) else np.nan

    st = p[p["play_type"].isin(ST_TYPES) & p["epa"].notna()]
    st_for = st.groupby(["game_id", "posteam"])["epa"].agg(["sum", "size"])
    st_for.index.names = ["game_id", "team"]
    st_ag = st.groupby(["game_id", "defteam"])["epa"].sum()
    st_ag.index.names = ["game_id", "team"]

    sc = p[p["epa"].notna() & ((p["pass"] == 1) | (p["rush"] == 1))].copy()
    yds = sc["yards_gained"].fillna(0)
    sc["expl"] = np.where(sc["pass"] == 1, yds >= PASS_EXPLOSIVE, yds >= RUSH_EXPLOSIVE).astype(float)
    td = p[(p["down"] == 3) & ((p["third_down_converted"] == 1) | (p["third_down_failed"] == 1))].copy()
    td["conv"] = (td["third_down_converted"] == 1).astype(float)

    d = p[p["fixed_drive"].notna()].copy()
    owner = (d.groupby(["game_id", "fixed_drive"])["posteam"].agg(lambda s: s.value_counts().index[0])
             .rename("owner").reset_index())
    d = d.merge(owner, on=["game_id", "fixed_drive"])
    opp = d.groupby(["game_id", "fixed_drive", "owner"])["defteam"].agg(lambda s: s.value_counts().index[0])
    own = d[d["posteam"] == d["owner"]]
    gain = (own["posteam_score_post"] - own["posteam_score"]).clip(lower=0).fillna(0)
    pts = gain.groupby([own["game_id"], own["fixed_drive"], own["owner"]]).sum().reindex(opp.index, fill_value=0.0)
    dr = pd.DataFrame({"pts": pts, "opp": opp}).reset_index()

    rows = []
    for k, team_col in (("off", "posteam"), ("def", "defteam")):
        o = pd.DataFrame({
            f"plays_{k}": sc.groupby(["game_id", team_col]).size(),
            f"explosive_{k}": sc.groupby(["game_id", team_col])["expl"].sum(),
        })
        o.index.names = ["game_id", "team"]
        t3 = td.groupby(["game_id", team_col])["conv"].agg(["size", "sum"])
        t3.index.names = ["game_id", "team"]
        o = o.join(t3.rename(columns={"size": f"td_att_{k}", "sum": f"td_conv_{k}"}), how="outer")
        dk = "owner" if k == "off" else "opp"
        dd = dr.groupby(["game_id", dk])["pts"].agg(["size", "sum"])
        dd.index.names = ["game_id", "team"]
        o = o.join(dd.rename(columns={"size": f"drives_{k}", "sum": f"drive_pts_{k}"}), how="outer")
        rows.append(o)
    out = rows[0].join(rows[1], how="outer")
    out = out.join(st_for.rename(columns={"sum": "st_epa_for", "size": "st_plays"}), how="outer")
    out = out.join(st_ag.rename("st_epa_against"), how="outer")
    out = out.fillna(0.0).reset_index()
    out["season"] = season
    return out


def download(last_season: int, out_dir: str | Path = EXT_DIR, ext_panels: bool = False,
             refresh_seasons: tuple[int, ...] = ()) -> Path:
    """Build ``team_game_drives.parquet`` for seasons 1999..last_season (holdout skipped).

    With ``ext_panels`` the same download also writes the ``nflverse_ext`` team and QB panels for seasons they
    lack (saves fetching play-by-play twice; injuries still come from ``nflverse_ext.download``).
    """
    import httpx

    from nfl_market.data import nflverse_ext as ext

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "drives_manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    old = pd.read_parquet(out / DRIVE_PANEL) if (out / DRIVE_PANEL).exists() else pd.DataFrame(columns=["season"])
    old = old[~old["season"].astype(int).isin(set(refresh_seasons))]
    frames, have = [old], set(old["season"].astype(int))
    ext_t = pd.read_parquet(out / ext.TEAM_PANEL) if (out / ext.TEAM_PANEL).exists() else pd.DataFrame(columns=["season"])
    ext_q = pd.read_parquet(out / ext.QB_PANEL) if (out / ext.QB_PANEL).exists() else pd.DataFrame(columns=["season"])
    have_ext = set(ext_t["season"].astype(int))
    et, eq = [ext_t], [ext_q]
    cols = sorted(set(PBP_COLUMNS) | set(ext.PBP_COLUMNS))
    for s in _seasons(FIRST_PBP_SEASON, last_season):
        need_ext = ext_panels and s not in have_ext
        if s in have and not need_ext:
            continue
        raw = out / f"pbp_{s}.parquet"
        try:
            manifest[f"pbp_{s}"] = _fetch(PBP_URL.format(season=s), raw)
        except httpx.HTTPError as exc:
            print(f"pbp {s}: {exc}")
            continue
        pbp = pd.read_parquet(raw, columns=cols)
        raw.unlink()
        if s not in have:
            frames.append(reduce_pbp(pbp))
        if need_ext:
            t, q = ext.reduce_pbp(pbp[ext.PBP_COLUMNS])
            et.append(t)
            eq.append(q)
        print(f"pbp {s}: reduced")
    banned = holdout_seasons()
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if df["season"].astype(int).isin(banned).any():
        raise AssertionError("holdout season in drives panel")
    df.to_parquet(out / DRIVE_PANEL, index=False)
    if ext_panels:
        for name, fr in ((ext.TEAM_PANEL, et), (ext.QB_PANEL, eq)):
            e = pd.concat([f for f in fr if len(f)], ignore_index=True)
            if e["season"].astype(int).isin(banned).any():
                raise AssertionError(f"holdout season in {name}")
            e.to_parquet(out / name, index=False)
    man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return out


def load_drive_panel(out_dir: str | Path = EXT_DIR) -> pd.DataFrame:
    path = Path(out_dir) / DRIVE_PANEL
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m nfl_market.data.nflverse_drives`")
    df = pd.read_parquet(path)
    if df["season"].astype(int).isin(holdout_seasons()).any():
        raise AssertionError("holdout season in drives panel")
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download nflverse play-by-play and build the drives panel")
    ap.add_argument("--last-season", type=int, default=2024)
    ap.add_argument("--refresh", type=int, nargs="*", default=[], help="seasons to re-download (live season)")
    ap.add_argument("--ext-panels", action="store_true", help="also write the nflverse_ext team/QB panels")
    a = ap.parse_args()
    print(download(a.last_season, ext_panels=a.ext_panels, refresh_seasons=tuple(a.refresh)))
