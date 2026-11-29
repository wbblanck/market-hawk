"""Point-in-time pace, play-volume and scoring-spread features for totals (research, 2026-11-29).

Feature registry v4 candidates (status: research only, not in any production model). Per side (``home_`` /
``away_``) for a game with prediction time T, from history games with ``label_available_at_utc < T``:

=================  ==========================================================================================
off_sps_ewm        EWMA of the offense's neutral-situation seconds per snap (``nflverse_ext.reduce_pace``:
                   quarters 1-3, downs 1-2, score within 10); lower = faster
off_npr_ewm        EWMA of the offense's neutral-situation pass rate
plays_ewm          EWMA of total offensive + defensive snaps in the team's games (game volume)
tot_ewm            EWMA of the final total (both teams' points) in the team's games
tot_sd16           SD of the final total over the team's last <= 16 games (NaN with fewer than 4)
=================  ==========================================================================================

Game-level: ``pace_sum`` (home + away off_sps_ewm), ``npr_sum``, ``plays_sum``, ``tot_ewm_sum`` and
``tot_sd_mean``. EWMA alpha 0.10 per game, continued across seasons (same constant as ``features.external``);
window 16 and the minimum of 4 games were fixed before the first scored run and are not tuned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_market.data.games import franchise
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_time, to_ns

EWM_ALPHA = 0.10
SD_GAMES = 16
SD_MIN = 4
PACE_SIDE: tuple[str, ...] = ("off_sps_ewm", "off_npr_ewm", "plays_ewm", "tot_ewm", "tot_sd16")
PACE_GAME: tuple[str, ...] = ("pace_sum", "npr_sum", "plays_sum", "tot_ewm_sum", "tot_sd_mean")
PACE_COLUMNS: tuple[str, ...] = tuple(f"{s}_{c}" for s in ("home", "away") for c in PACE_SIDE) + PACE_GAME


def _fr(games: pd.DataFrame, side: str) -> np.ndarray:
    col = f"{side}_franchise"
    s = games[col] if col in games.columns else franchise(games[f"{side}_team"])
    return s.astype(str).to_numpy()


def _ewm_shifted(x: pd.Series) -> np.ndarray:
    """a[k] = EWMA through game k-1 (a[0] = NaN)."""
    e = x.ewm(alpha=EWM_ALPHA, adjust=False, ignore_na=True).mean().to_numpy(float)
    return np.concatenate([[np.nan], e])


class PaceFeatures:
    """Builder bound to one training history (only its labelled games can contribute)."""

    def __init__(self, history: pd.DataFrame, pace: pd.DataFrame, team: pd.DataFrame):
        hist = history.loc[labelled(history)]
        if len(hist) and is_holdout(hist["game_id"]).any():
            raise ValueError("PaceFeatures: holdout games in history")
        tot = (hist["home_score"] + hist["away_score"]).to_numpy(float)
        side = pd.concat([
            pd.DataFrame({"game_id": hist["game_id"].to_numpy(), "fr": _fr(hist, s), "tot": tot,
                          "label": hist["label_available_at_utc"].to_numpy(), "ko": hist["kickoff_utc"].to_numpy()})
            for s in ("home", "away")])
        pc = pace.copy()
        pc["fr"] = franchise(pc["team"]).astype(str)
        pc["sps"] = np.where(pc["neutral_secs_n"] > 0, pc["neutral_secs"] / pc["neutral_secs_n"].clip(lower=1), np.nan)
        pc.loc[pc["sps"] < 10, "sps"] = np.nan  # seasons without a usable game clock (1999) read ~1 s/snap
        pc["npr"] = np.where(pc["neutral_snaps"] > 0, pc["neutral_pass"] / pc["neutral_snaps"].clip(lower=1), np.nan)
        tm = team.copy()
        tm["fr"] = franchise(tm["team"]).astype(str)
        tm["vol"] = tm["plays_off"].fillna(0) + tm["plays_def"].fillna(0)
        p = (side.merge(pc[["game_id", "fr", "sps", "npr"]], on=["game_id", "fr"], how="left")
             .merge(tm[["game_id", "fr", "vol"]], on=["game_id", "fr"], how="left"))
        p.loc[p["vol"] <= 0, "vol"] = np.nan
        p = p.sort_values(["fr", "label", "ko", "game_id"]).reset_index(drop=True)
        self.teams: dict[str, dict] = {}
        for fr, g in p.groupby("fr", sort=False):
            t = g["tot"].to_numpy(float)
            sd = pd.Series(t).rolling(SD_GAMES, min_periods=SD_MIN).std().to_numpy()
            self.teams[fr] = {"label": to_ns(g["label"]), "off_sps_ewm": _ewm_shifted(g["sps"]),
                              "off_npr_ewm": _ewm_shifted(g["npr"]), "plays_ewm": _ewm_shifted(g["vol"]),
                              "tot_ewm": _ewm_shifted(g["tot"]), "tot_sd16": np.concatenate([[np.nan], sd])}

    def features(self, rows: pd.DataFrame) -> pd.DataFrame:
        """PACE_COLUMNS for ``rows`` (indexed like ``rows``); scores of ``rows`` are never read."""
        T = to_ns(prediction_time(rows))
        out = {}
        for side in ("home", "away"):
            frs = _fr(rows, side)
            cols = {c: np.full(len(rows), np.nan) for c in PACE_SIDE}
            for fr in np.unique(frs):
                a = self.teams.get(fr)
                if a is None:
                    continue
                idx = np.flatnonzero(frs == fr)
                k = np.searchsorted(a["label"], T[idx], side="left")
                for c in PACE_SIDE:
                    cols[c][idx] = a[c][k]
            out.update({f"{side}_{c}": v for c, v in cols.items()})
        df = pd.DataFrame(out, index=rows.index)
        df["pace_sum"] = df["home_off_sps_ewm"] + df["away_off_sps_ewm"]
        df["npr_sum"] = df["home_off_npr_ewm"] + df["away_off_npr_ewm"]
        df["plays_sum"] = df["home_plays_ewm"] + df["away_plays_ewm"]
        df["tot_ewm_sum"] = df["home_tot_ewm"] + df["away_tot_ewm"]
        df["tot_sd_mean"] = (df["home_tot_sd16"] + df["away_tot_sd16"]) / 2
        return df[list(PACE_COLUMNS)]
