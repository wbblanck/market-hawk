"""Build the raw-play-by-play team-game panel for the recent-form study (research only).

Reads nflverse ``play_by_play_<season>.parquet`` (one season at a time, reduced and discarded) and writes
``data/raw/form/side_game.parquet``: one row per (game_id, offense team) with the offense's own stats and the
opponent's (= this offense's defence) in the same row's counterpart row. Seasons 2011-2024 and 2026 (the live
season). The 2025 season is the locked holdout: it is never downloaded here (``--holdout-experiment`` goes
through ``nfl_market.holdout.read_holdout`` and is only used by the one frozen final run).

Columns (offense side unless stated; ``def_*`` families are the opponent offense's value in the same game):

* ``plays, epa, succ`` pass + rush plays with EPA (kneels and spikes excluded by nflverse's flags);
  ``pass_plays, pass_epa, pass_succ`` dropbacks incl. sacks; ``rush_plays, rush_epa, rush_succ``.
* ``ng_plays, ng_epa`` the same all-play EPA on plays with 0.05 < win prob < 0.95 (garbage time removed).
* ``expl`` explosive plays (pass gain >= 20 or rush gain >= 10); ``sacks`` sacks taken.
* ``ints, fum_lost, fum`` interceptions thrown, fumbles lost, fumbles (any recovery).
* ``st_kick_epa`` team's kicking-unit EPA on kickoffs + punts (return effects included) minus the opponent's
  on its own kicks (net special-teams EPA from this team's view); ``fg_att, fg_made, fg_epa, fg_exp`` field
  goal attempts / makes / EPA / expected makes from a pooled distance logistic.
* ``pts_off`` offense-only points (offensive TD, FG, XP, 2-pt, safety against excluded).

Nothing here reads the nflverse ``spread_line``/``total_line``/``vegas_*`` columns.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import FRANCHISE_MAP
from nfl_market.holdout import holdout_seasons

RAW = ROOT / "data" / "raw" / "form"
OUT = RAW / "side_game.parquet"
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
SEASONS = list(range(2011, 2025)) + [2026]
COLS = ["game_id", "season", "season_type", "week", "posteam", "defteam", "play_type", "pass", "rush", "epa",
        "success", "wp", "yards_gained", "sack", "interception", "fumble", "fumble_lost", "kick_distance",
        "field_goal_result", "field_goal_attempt", "touchdown", "td_team", "extra_point_result",
        "two_point_conv_result", "return_touchdown", "safety", "pass_touchdown", "rush_touchdown"]


def fetch(season: int, path: Path) -> Path:
    if season in holdout_seasons():
        raise ValueError(f"{season} is a locked holdout season")
    if not path.exists():
        import httpx

        r = httpx.get(URL.format(season=season), follow_redirects=True, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def reduce_season(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    for c in ("posteam", "defteam", "td_team"):
        p[c] = p[c].replace(FRANCHISE_MAP)
    gk = ["game_id", "posteam"]
    scrim = p[p["posteam"].notna() & ((p["pass"] == 1) | (p["rush"] == 1)) & p["epa"].notna()].copy()
    scrim["ng"] = scrim["wp"].between(0.05, 0.95)
    scrim["is_pass"] = scrim["pass"] == 1
    scrim["expl"] = np.where(scrim["is_pass"], scrim["yards_gained"] >= 20, scrim["yards_gained"] >= 10)
    scrim["succ_f"] = scrim["success"].astype(float)

    def agg(df, prefix):
        g = df.groupby(gk)
        return pd.DataFrame({
            f"{prefix}plays": g.size(), f"{prefix}epa": g["epa"].sum(), f"{prefix}succ": g["succ_f"].sum()})

    out = agg(scrim, "")
    out = out.join(agg(scrim[scrim["is_pass"]], "pass_")).join(agg(scrim[~scrim["is_pass"]], "rush_"))
    ng = scrim[scrim["ng"]].groupby(gk)
    out["ng_plays"], out["ng_epa"] = ng.size(), ng["epa"].sum()
    out["expl"] = scrim.groupby(gk)["expl"].sum()
    out["sacks"] = scrim.groupby(gk)["sack"].sum()
    out["ints"] = scrim.groupby(gk)["interception"].sum()
    # fumbles by the offense (posteam)
    out["fum"] = scrim.groupby(gk)["fumble"].sum()
    out["fum_lost"] = scrim.groupby(gk)["fumble_lost"].sum()
    # special teams: kicking team's EPA (posteam on kickoff/punt) and field goals
    ko = p[p["play_type"].isin(["kickoff", "punt"]) & p["epa"].notna() & p["posteam"].notna()]
    st = ko.groupby(gk)["epa"].sum().rename("kick_epa_for")
    fg = p[(p["field_goal_attempt"] == 1) & p["posteam"].notna()].copy()
    fg["made"] = (fg["field_goal_result"] == "made").astype(float)
    fg["kd"] = fg["kick_distance"]
    fgg = fg.groupby(gk)
    out["fg_att"], out["fg_made"] = fgg.size(), fgg["made"].sum()
    out["fg_epa"] = fgg["epa"].sum()
    out["kick_epa_for"] = st
    out = out.fillna(0.0)
    # offense-only points
    pts = p[p["posteam"].notna()].copy()
    td = ((pts["touchdown"] == 1) & (pts["td_team"] == pts["posteam"]) & ((pts["pass_touchdown"] == 1) | (pts["rush_touchdown"] == 1)))
    pts["pts"] = (6 * td + 3 * (pts["field_goal_result"] == "made") + 1 * (pts["extra_point_result"] == "good")
                  + 2 * (pts["two_point_conv_result"] == "success"))
    out["pts_off"] = pts.groupby(gk)["pts"].sum().reindex(out.index).fillna(0.0)
    out = out.reset_index().rename(columns={"posteam": "team"})
    meta = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"),
                                    season_type=("season_type", "first")).reset_index()
    out = out.merge(meta, on="game_id")
    # opponent (defence) key
    opp = p[p["posteam"].notna()].groupby(["game_id", "posteam"])["defteam"].first().reset_index()
    opp = opp.rename(columns={"posteam": "team", "defteam": "opp"})
    out = out.merge(opp, on=["game_id", "team"], how="left")
    fgd = fg[["kd", "made"]].dropna()
    return out, fgd


def build(seasons=SEASONS) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    parts, fgs = [], []
    for s in seasons:
        f = fetch(s, RAW / f"pbp_{s}.parquet")
        p = pd.read_parquet(f, columns=COLS)
        # keep playoffs: nflverse season_type REG/POST
        o, fgd = reduce_season(p)
        parts.append(o)
        fgs.append(fgd)
        print(s, len(o), flush=True)
    panel = pd.concat(parts, ignore_index=True)
    fgd = pd.concat(fgs)
    # pooled FG make probability by distance (logistic on distance), for expected makes
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6).fit(fgd[["kd"]].to_numpy(), fgd["made"].to_numpy())
    # expected makes need per-attempt distance: recompute by season below
    exp_parts = []
    for s in seasons:
        p = pd.read_parquet(RAW / f"pbp_{s}.parquet", columns=["game_id", "posteam", "field_goal_attempt", "kick_distance"])
        p = p[(p["field_goal_attempt"] == 1) & p["posteam"].notna() & p["kick_distance"].notna()].copy()
        p["posteam"] = p["posteam"].replace(FRANCHISE_MAP)
        p["pm"] = lr.predict_proba(p[["kick_distance"]].to_numpy())[:, 1]
        exp_parts.append(p.groupby(["game_id", "posteam"])["pm"].sum().rename("fg_exp").reset_index().rename(columns={"posteam": "team"}))
    panel = panel.merge(pd.concat(exp_parts), on=["game_id", "team"], how="left")
    panel["fg_exp"] = panel["fg_exp"].fillna(0.0)
    panel["team"] = panel["team"].replace(FRANCHISE_MAP)
    panel["opp"] = panel["opp"].replace(FRANCHISE_MAP)
    return panel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    panel = build()
    panel.to_parquet(OUT)
    print(panel.shape, OUT)
