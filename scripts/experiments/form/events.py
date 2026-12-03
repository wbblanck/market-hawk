"""Event indicators per (game, side) for the attribution analysis (research only).

Events (all known before kickoff except the QB starter, which is ex post and used for explanation only):

* ``qb``       starting QB differs from the same team's previous game this season (week >= 2 games only).
* ``d_off``    |change| in the number of RB/WR/TE/OL players on the final weekly injury report as Out or Doubtful,
               versus the team's previous game (so an injury and the return from it both count).
* ``d_def``    same for DL/LB/DB.
* ``short``    rest <= 5 days; ``postbye`` rest >= 10 days (transient, game-level shocks).
* ``away2``    away game after an away game (travel).
Snap-weighted sensitivity (``w_off``, ``w_def``): each listed player counts by his average offence/defence snap share over
the team's previous three games (nflverse snap counts, from Pro-Football-Reference: attribution only, never a model input).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from formlib import ROOT
from nfl_market.data.games import FRANCHISE_MAP, load_games

EXT = ROOT / "data" / "raw" / "nflverse_ext"
RAW = ROOT / "data" / "raw" / "form"
OFF_POS = {"RB", "FB", "WR", "TE", "T", "G", "C", "OL", "OT", "OG"}
DEF_POS = {"DE", "DT", "DL", "NT", "LB", "ILB", "OLB", "MLB", "CB", "S", "SS", "FS", "DB", "SAF"}
OUT = ("Out", "Doubtful")


def _norm(n):
    return re.sub(r"[^a-z]", "", str(n).lower().replace("jr", "").replace("sr", ""))


def snap_panel():
    parts = []
    for y in range(2013, 2025):
        f = RAW / f"snap_{y}.parquet"
        if not f.exists():
            import httpx

            r = httpx.get(f"https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{y}.parquet",
                          follow_redirects=True, timeout=120)
            r.raise_for_status()
            f.write_bytes(r.content)
        parts.append(pd.read_parquet(f))
    s = pd.concat(parts)
    s = s[s["game_type"] == "REG"].copy()
    s["team"] = s["team"].replace(FRANCHISE_MAP)
    s["nm"] = s["player"].map(_norm)
    return s


def build(obs_g: pd.DataFrame, teams: list[str], with_snaps: bool = True) -> dict[str, np.ndarray]:
    """Return {event: (n_games, 2) array} aligned with ``obs_g`` rows, columns (home, away)."""
    g = obs_g[["game_id", "season", "week", "game_type", "hi", "ai", "kickoff"]].copy()
    gm = load_games().set_index("game_id")
    long = pd.concat([
        pd.DataFrame({"game_id": g["game_id"], "side": 0, "team": [teams[i] for i in g["hi"]], "season": g["season"],
                      "week": g["week"], "kickoff": g["kickoff"], "gt": g["game_type"],
                      "rest": gm.loc[g["game_id"], "home_rest"].to_numpy(), "away": False}),
        pd.DataFrame({"game_id": g["game_id"], "side": 1, "team": [teams[i] for i in g["ai"]], "season": g["season"],
                      "week": g["week"], "kickoff": g["kickoff"], "gt": g["game_type"],
                      "rest": gm.loc[g["game_id"], "away_rest"].to_numpy(), "away": True}),
    ]).sort_values(["team", "kickoff"]).reset_index(drop=True)
    # QB starters
    qb = pd.read_parquet(EXT / "qb_game.parquet")
    qb["team"] = qb["team"].replace(FRANCHISE_MAP)
    st = qb.sort_values(["dropbacks", "player_id"], ascending=[False, True]).drop_duplicates(["game_id", "team"])
    long = long.merge(st[["game_id", "team", "player_id"]].rename(columns={"player_id": "qb_id"}), on=["game_id", "team"], how="left")
    long["prev_qb"] = long.groupby(["team", "season"])["qb_id"].shift(1)
    long["qb"] = ((long["prev_qb"].notna()) & long["qb_id"].notna() & (long["qb_id"] != long["prev_qb"])).astype(float)
    # starter quality gap (EPA per dropback over his previous 16 games, shrunk with 200 pseudo-dropbacks, as-of the game)
    qbp = qb.merge(g[["game_id", "kickoff"]], on="game_id").sort_values(["player_id", "kickoff"])
    ce = qbp.groupby("player_id")["qb_epa"].transform(lambda x: x.shift(1).rolling(16, min_periods=1).sum())
    cd = qbp.groupby("player_id")["dropbacks"].transform(lambda x: x.shift(1).rolling(16, min_periods=1).sum())
    qbp["prior"] = (ce / (cd + 200)).fillna(0.0)
    pr = qbp.drop_duplicates(["game_id", "team", "player_id"]).set_index(["game_id", "team", "player_id"])["prior"]
    long["qb_prior"] = pr.reindex(pd.MultiIndex.from_arrays([long["game_id"], long["team"], long["qb_id"]])).to_numpy()
    long["old_prior"] = long.groupby(["team", "season"])["qb_prior"].shift(1)
    long["dq"] = np.where(long["qb"] > 0, long["qb_prior"] - long["old_prior"], 0.0)
    long["dq"] = np.nan_to_num(long["dq"])
    # injuries
    inj = pd.read_parquet(EXT / "injuries.parquet")
    inj = inj[(inj["game_type"] == "REG") & inj["report_status"].isin(OUT)].copy()
    inj["team"] = inj["team"].replace(FRANCHISE_MAP)
    inj["unit"] = np.where(inj["position"].isin(OFF_POS), "off", np.where(inj["position"].isin(DEF_POS), "def", "other"))
    inj = inj[inj["unit"] != "other"].drop_duplicates(["season", "week", "team", "gsis_id"])
    cnt = inj.groupby(["season", "week", "team", "unit"]).size().unstack(fill_value=0).reset_index()
    for u in ("off", "def"):
        if u not in cnt:
            cnt[u] = 0
    long = long.merge(cnt.rename(columns={"off": "n_off", "def": "n_def"})[["season", "week", "team", "n_off", "n_def"]],
                      on=["season", "week", "team"], how="left")
    covered = long["season"].between(2012, 2024)
    for c in ("n_off", "n_def"):
        long[c] = long[c].fillna(0.0)
        long[f"prev_{c}"] = long.groupby(["team", "season"])[c].shift(1)
    long["d_off"] = (long["n_off"] - long["prev_n_off"]).abs().fillna(0.0)
    long["d_def"] = (long["n_def"] - long["prev_n_def"]).abs().fillna(0.0)
    long["sd_off"] = (long["n_off"] - long["prev_n_off"]).fillna(0.0)      # signed: more starters out = positive
    long["sd_def"] = (long["n_def"] - long["prev_n_def"]).fillna(0.0)
    long["short"] = (long["rest"] <= 5).astype(float)
    long["postbye"] = (long["rest"] >= 10).astype(float)
    prev_away = long.groupby(["team", "season"])["away"].shift(1)
    long["away2"] = (long["away"] & prev_away.fillna(False).astype(bool)).astype(float)
    # snap-weighted version
    long["w_off"], long["w_def"], long["sw_off"], long["sw_def"] = 0.0, 0.0, 0.0, 0.0
    if with_snaps:
        sn = snap_panel()
        sn = sn.sort_values(["team", "player", "season", "week"])
        # prior three games' average snap share for each (team, player, season, week)
        sn["o3"] = sn.groupby(["team", "nm", "season"])["offense_pct"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        sn["d3"] = sn.groupby(["team", "nm", "season"])["defense_pct"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        key = sn.set_index(["team", "nm", "season", "week"])[["o3", "d3"]]
        key = key[~key.index.duplicated()]
        inj["nm"] = inj["full_name"].map(_norm)
        # snap shares measured at the injury week (the player may be out that week, so use previous weeks: carry last known)
        last = sn.sort_values(["team", "nm", "season", "week"])
        lk = last.groupby(["team", "nm", "season"]).apply(lambda d: d.set_index("week")[["offense_pct", "defense_pct"]], include_groups=False)
        def share(r):
            try:
                d = lk.loc[(r.team, r.nm, r.season)]
            except KeyError:
                return (0.0, 0.0)
            d = d[d.index < r.week].tail(3)
            return (float(d["offense_pct"].mean()) if len(d) else 0.0, float(d["defense_pct"].mean()) if len(d) else 0.0)
        sh = inj.apply(lambda r: share(r), axis=1, result_type="expand")
        inj["so"], inj["sd"] = sh[0].fillna(0.0), sh[1].fillna(0.0)
        wk = inj[inj["season"] >= 2013].groupby(["season", "week", "team"]).agg(wo=("so", "sum"), wd=("sd", "sum")).reset_index()
        long = long.merge(wk, on=["season", "week", "team"], how="left")
        for c, n in (("wo", "w_off"), ("wd", "w_def")):
            long[c] = long[c].fillna(0.0)
            long[f"prev_{n}"] = long.groupby(["team", "season"])[c].shift(1)
            long[n] = (long[c] - long[f"prev_{n}"]).abs().fillna(0.0)
            long["s" + n] = (long[c] - long[f"prev_{n}"]).fillna(0.0)
    long["inj_covered"] = covered.astype(float)
    ev = {}
    for name in ("qb", "dq", "sd_off", "sd_def", "sw_off", "sw_def", "d_off", "d_def", "short", "postbye", "away2", "w_off", "w_def", "inj_covered"):
        a = np.zeros((len(g), 2))
        m = long.set_index(["game_id", "side"])[name]
        a[:, 0] = m.reindex(pd.MultiIndex.from_arrays([g["game_id"], np.zeros(len(g), int)])).to_numpy()
        a[:, 1] = m.reindex(pd.MultiIndex.from_arrays([g["game_id"], np.ones(len(g), int)])).to_numpy()
        ev[name] = np.nan_to_num(a)
    # no injury data before 2012: zero out injury events there
    cov = ev["inj_covered"]
    for k in ("d_off", "d_def", "w_off", "w_def", "sd_off", "sd_def", "sw_off", "sw_def"):
        ev[k] = ev[k] * cov
    return ev
