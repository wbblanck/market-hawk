"""Point-in-time coverage and run-direction matchup features (exploratory, 2026-11-29).

Built from ``nfl_market.data.nflverse_charting`` (nflverse play-by-play + participation coverage tags, 2018 on).
Used only by ``scripts/experiments/matchup_backtest.py``; no production model reads these columns.

Constants (fixed before the first scored run, not tuned):

* DECAY = 0.90 per team game (same memory as the EPA EWMA alpha 0.10), carried across seasons.
* Every play quantity is centred on the league value for its (season, week), computed from the games in the
  training history only. This removes the 2022 -> 2023 change of charting source (NGS -> FTN), where the
  league man-coverage share jumps from about 29% to about 45%.
* Shrinkage: EPA splits use K_EPA = 60 pseudo-plays at 0 (league); rates use K_RATE = 40 pseudo-plays at 0.

Per side (``home_`` / ``away_``), using only games with ``label_available_at_utc < T``:

=================  ==========================================================================================
off_vs_man         offence EPA/dropback vs man coverage minus league (decayed, shrunk)
off_vs_zone        same vs zone coverage
off_vs_open        same vs middle-of-field-open shells (Cover 2, 2-man, 4, 6)
off_vs_closed      same vs middle-closed shells (Cover 0, 1, 3)
off_out_rate       share of designed runs to the outside (run_gap == end) minus league
off_out_epa        EPA per outside run minus league
off_in_epa         EPA per inside run (middle/guard/tackle) minus league
def_man            share of dropbacks faced in man coverage minus league
def_open           share of tagged shells that are middle-open minus league
def_out_epa        EPA per outside run allowed minus league
def_in_epa         EPA per inside run allowed minus league
cov_mm             (off_vs_man - off_vs_zone) x opponent def_man: positive = the offence faces more of the
                   coverage family it does better against
mofo_mm            (off_vs_open - off_vs_closed) x opponent def_open
run_mm             off_out_rate x (opponent def_out_epa - opponent def_in_epa): positive = the offence runs
                   outside more and the opponent is weaker outside than inside
=================  ==========================================================================================

Games before 2018 have no coverage tags: every column is NaN there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_market.data.games import franchise
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_time, to_ns

DECAY = 0.90
K_EPA = 60.0
K_RATE = 40.0

COMP_SIDE = ("off_vs_man", "off_vs_zone", "off_vs_open", "off_vs_closed", "off_out_epa", "off_in_epa",
             "def_out_epa", "def_in_epa")
TEND_SIDE = ("def_man", "def_open", "off_out_rate")
MM_SIDE = ("cov_mm", "mofo_mm", "run_mm")
SIDES = ("home", "away")
MM_COLUMNS = tuple(f"{s}_{c}" for s in SIDES for c in MM_SIDE)
TEND_COLUMNS = tuple(f"{s}_{c}" for s in SIDES for c in TEND_SIDE)
COMP_COLUMNS = tuple(f"{s}_{c}" for s in SIDES for c in COMP_SIDE)
ALL_COLUMNS = MM_COLUMNS + TEND_COLUMNS + COMP_COLUMNS

# (numerator, denominator, league-mean key, shrinkage) for each per-team decayed quantity
_OFF = {"off_vs_man": ("o_epa_man", "o_n_man", "epa_man", K_EPA),
        "off_vs_zone": ("o_epa_zone", "o_n_zone", "epa_zone", K_EPA),
        "off_vs_open": ("o_epa_open", "o_n_open", "epa_open", K_EPA),
        "off_vs_closed": ("o_epa_closed", "o_n_closed", "epa_closed", K_EPA),
        "off_out_rate": ("o_n_out", "o_n_run", "out_rate", K_RATE),
        "off_out_epa": ("o_epa_out", "o_n_out", "epa_out", K_EPA),
        "off_in_epa": ("o_epa_in", "o_n_in", "epa_in", K_EPA)}
_DEF = {"def_man": ("d_n_man", "d_n_cov", "man_rate", K_RATE),
        "def_open": ("d_n_open", "d_n_shell", "open_rate", K_RATE),
        "def_out_epa": ("d_epa_out", "d_n_out", "epa_out", K_EPA),
        "def_in_epa": ("d_epa_in", "d_n_in", "epa_in", K_EPA)}


def team_game_table(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team) with offence and defence sums from the charting play panel."""
    p = plays.copy()
    db = p["is_dropback"] == 1
    run = p["is_run"] == 1
    man, zone = db & (p["cov_man"] == 1), db & (p["cov_man"] == 0)
    opn, cls = db & (p["cov_open"] == 1), db & (p["cov_open"] == 0)
    out, inn = run & (p["run_out"] == 1), run & (p["run_out"] == 0)
    cols = {"n_man": man, "n_zone": zone, "n_open": opn, "n_closed": cls, "n_out": out, "n_in": inn,
            "n_run": run & p["run_out"].notna()}
    for k, m in cols.items():
        p[k] = m.astype(float)
    for k, m in (("epa_man", man), ("epa_zone", zone), ("epa_open", opn), ("epa_closed", cls),
                 ("epa_out", out), ("epa_in", inn)):
        p[k] = np.where(m, p["epa"], 0.0)
    p["n_cov"] = p["n_man"] + p["n_zone"]
    p["n_shell"] = p["n_open"] + p["n_closed"]
    sums = ["n_man", "n_zone", "n_open", "n_closed", "n_out", "n_in", "n_run", "n_cov", "n_shell",
            "epa_man", "epa_zone", "epa_open", "epa_closed", "epa_out", "epa_in"]
    off = p.groupby(["game_id", "season", "week", "posteam"])[sums].sum().reset_index()
    off = off.rename(columns={"posteam": "team", **{c: f"o_{c}" for c in sums}})
    dfn = p.groupby(["game_id", "defteam"])[sums].sum().reset_index()
    dfn = dfn.rename(columns={"defteam": "team", **{c: f"d_{c}" for c in sums}})
    return off.merge(dfn, on=["game_id", "team"], how="outer")


class MatchupFeatures:
    """Feature builder bound to one training history (only its labelled games contribute)."""

    def __init__(self, history: pd.DataFrame, table: pd.DataFrame):
        hist = history.loc[labelled(history)]
        if len(hist) and is_holdout(hist["game_id"]).any():
            raise ValueError("MatchupFeatures: holdout games in history")
        lab = hist.set_index("game_id")["label_available_at_utc"]
        ko = hist.set_index("game_id")["kickoff_utc"]
        t = table[table["game_id"].isin(lab.index)].copy()
        t["label"], t["ko"] = t["game_id"].map(lab), t["game_id"].map(ko)
        t["fr"] = franchise(t["team"]).astype(str)
        # league (season, week) means from offence sums (each play counted once)
        wk = t.groupby(["season", "week"])[[c for c in t.columns if c.startswith("o_")]].sum()
        lg = pd.DataFrame(index=wk.index)
        for key, num, den in (("epa_man", "o_epa_man", "o_n_man"), ("epa_zone", "o_epa_zone", "o_n_zone"),
                              ("epa_open", "o_epa_open", "o_n_open"), ("epa_closed", "o_epa_closed", "o_n_closed"),
                              ("epa_out", "o_epa_out", "o_n_out"), ("epa_in", "o_epa_in", "o_n_in"),
                              ("out_rate", "o_n_out", "o_n_run"), ("man_rate", "o_n_man", "o_n_cov"),
                              ("open_rate", "o_n_open", "o_n_shell")):
            lg[key] = wk[num] / wk[den].where(wk[den] > 0)
        t = t.join(lg, on=["season", "week"])
        t = t.sort_values(["fr", "label", "ko", "game_id"]).reset_index(drop=True)
        self.teams: dict[str, dict] = {}
        for fr, g in t.groupby("fr", sort=False):
            a = {"label": to_ns(g["label"])}
            for name, (num, den, key, _k) in {**_OFF, **_DEF}.items():
                n = g[den].fillna(0.0).to_numpy(float)
                c = (g[num].fillna(0.0) - g[den].fillna(0.0) * g[key].fillna(0.0)).to_numpy(float)
                a[f"{name}_num"], a[f"{name}_den"] = _decayed_prefix(c), _decayed_prefix(n)
            self.teams[fr] = a

    def _side(self, fr: np.ndarray, T: np.ndarray) -> dict[str, np.ndarray]:
        cols = {c: np.full(len(fr), np.nan) for c in COMP_SIDE + TEND_SIDE}
        for f in np.unique(fr):
            a = self.teams.get(f)
            if a is None:
                continue
            idx = np.flatnonzero(fr == f)
            k = np.searchsorted(a["label"], T[idx], side="left")
            for name, (_n, _d, _key, kk) in {**_OFF, **_DEF}.items():
                den = a[f"{name}_den"][k]
                val = a[f"{name}_num"][k] / (den + kk)
                cols[name][idx] = np.where(den > 0, val, np.nan)
        return cols

    def features(self, rows: pd.DataFrame) -> pd.DataFrame:
        T = to_ns(prediction_time(rows))
        h = self._side(_fr(rows, "home"), T)
        a = self._side(_fr(rows, "away"), T)
        out = {}
        for s, me, op in (("home", h, a), ("away", a, h)):
            for c in COMP_SIDE + TEND_SIDE:
                out[f"{s}_{c}"] = me[c]
            out[f"{s}_cov_mm"] = (me["off_vs_man"] - me["off_vs_zone"]) * op["def_man"]
            out[f"{s}_mofo_mm"] = (me["off_vs_open"] - me["off_vs_closed"]) * op["def_open"]
            out[f"{s}_run_mm"] = me["off_out_rate"] * (op["def_out_epa"] - op["def_in_epa"])
        return pd.DataFrame(out, index=rows.index)[list(ALL_COLUMNS)]


def _decayed_prefix(x: np.ndarray) -> np.ndarray:
    """s[k] = sum_{i<k} DECAY^(k-1-i) x[i]; s[0] = 0."""
    s = np.zeros(len(x) + 1)
    for i, v in enumerate(x):
        s[i + 1] = DECAY * s[i] + v
    return s


def _fr(games: pd.DataFrame, side: str) -> np.ndarray:
    col = f"{side}_franchise"
    s = games[col] if col in games.columns else franchise(games[f"{side}_team"])
    return s.astype(str).to_numpy()
