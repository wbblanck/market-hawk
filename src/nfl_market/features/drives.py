"""Point-in-time special-teams, explosive-play, third-down and points-per-drive features (exploratory, 2026-11-29).

Built from ``nfl_market.data.nflverse_drives`` (nflverse play-by-play, 1999 on). Used only by
``scripts/experiments/drives_backtest.py``; no production model reads these columns.

Constants (fixed before the first scored run, not tuned): every feature is an EWMA with alpha 0.10 per team
game, continued across seasons (same memory as the production EPA EWMA in ``features.external``), of a per-game
value. Games with no denominator (e.g. no third downs) are skipped by the EWMA.

Per side (``home_`` / ``away_``), using only games with ``label_available_at_utc < T``:

=============  ==============================================================================================
st_net_ewm     net special-teams EPA per game (kickoff, punt, field goal, extra point; for minus against)
off_expl_ewm   explosive-play rate on offence (pass >= 20 yards, rush >= 10 yards, per pass/rush play)
def_expl_ewm   explosive-play rate allowed
off_3d_ewm     third-down conversion rate on offence
def_3d_ewm     third-down conversion rate allowed
off_ppd_ewm    points per offensive drive (owner's score change over the drive, try included)
def_ppd_ewm    points per drive allowed
=============  ==============================================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_market.data.games import franchise
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_time, to_ns

EWM_ALPHA = 0.10
ST_SIDE = ("st_net_ewm",)
DRIVE_SIDE = ("off_expl_ewm", "def_expl_ewm", "off_3d_ewm", "def_3d_ewm", "off_ppd_ewm", "def_ppd_ewm")
SIDES = ("home", "away")
ST_COLUMNS = tuple(f"{s}_{c}" for s in SIDES for c in ST_SIDE)
DRIVE_COLUMNS = tuple(f"{s}_{c}" for s in SIDES for c in DRIVE_SIDE)
EXPL_COLUMNS = tuple(c for c in DRIVE_COLUMNS if "expl" in c)
THIRD_COLUMNS = tuple(c for c in DRIVE_COLUMNS if "_3d_" in c)
PPD_COLUMNS = tuple(c for c in DRIVE_COLUMNS if "ppd" in c)
ALL_COLUMNS = ST_COLUMNS + DRIVE_COLUMNS

# feature -> (numerator column, denominator column or None for a per-game value)
_DEF = {"st_net_ewm": ("st_net", None),
        "off_expl_ewm": ("explosive_off", "plays_off"), "def_expl_ewm": ("explosive_def", "plays_def"),
        "off_3d_ewm": ("td_conv_off", "td_att_off"), "def_3d_ewm": ("td_conv_def", "td_att_def"),
        "off_ppd_ewm": ("drive_pts_off", "drives_off"), "def_ppd_ewm": ("drive_pts_def", "drives_def")}


def game_values(panel: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, team) per-game values that the EWMAs average (NaN where the denominator is 0)."""
    p = panel.copy()
    p["st_net"] = p["st_epa_for"] - p["st_epa_against"]
    out = p[["game_id", "team"]].copy()
    for name, (num, den) in _DEF.items():
        out[name] = p[num] if den is None else p[num] / p[den].where(p[den] > 0)
    return out


class DriveFeatures:
    """Feature builder bound to one training history (only its labelled games contribute)."""

    def __init__(self, history: pd.DataFrame, panel: pd.DataFrame):
        hist = history.loc[labelled(history)]
        if len(hist) and is_holdout(hist["game_id"]).any():
            raise ValueError("DriveFeatures: holdout games in history")
        v = game_values(panel)
        v = v[v["game_id"].isin(hist["game_id"])].copy()
        lab = hist.set_index("game_id")["label_available_at_utc"]
        ko = hist.set_index("game_id")["kickoff_utc"]
        v["label"], v["ko"] = v["game_id"].map(lab), v["game_id"].map(ko)
        v["fr"] = franchise(v["team"]).astype(str)
        v = v.sort_values(["fr", "label", "ko", "game_id"]).reset_index(drop=True)
        self.teams: dict[str, dict] = {}
        for fr, g in v.groupby("fr", sort=False):
            a = {"label": to_ns(g["label"])}
            for name in _DEF:
                e = g[name].ewm(alpha=EWM_ALPHA, adjust=False, ignore_na=True).mean().to_numpy()
                a[name] = np.concatenate([[np.nan], e])  # a[name][k] = EWMA through the team's game k-1
            self.teams[fr] = a

    def _side(self, fr: np.ndarray, T: np.ndarray) -> dict[str, np.ndarray]:
        cols = {c: np.full(len(fr), np.nan) for c in _DEF}
        for f in np.unique(fr):
            a = self.teams.get(f)
            if a is None:
                continue
            idx = np.flatnonzero(fr == f)
            k = np.searchsorted(a["label"], T[idx], side="left")
            for name in _DEF:
                cols[name][idx] = a[name][k]
        return cols

    def features(self, rows: pd.DataFrame) -> pd.DataFrame:
        """ALL_COLUMNS for ``rows`` (indexed like ``rows``); scores of ``rows`` are never read."""
        T = to_ns(prediction_time(rows))
        out = {}
        for s in SIDES:
            for c, val in self._side(_fr(rows, s), T).items():
                out[f"{s}_{c}"] = val
        return pd.DataFrame(out, index=rows.index)[list(ALL_COLUMNS)]


def _fr(games: pd.DataFrame, side: str) -> np.ndarray:
    col = f"{side}_franchise"
    s = games[col] if col in games.columns else franchise(games[f"{side}_team"])
    return s.astype(str).to_numpy()
