"""Non-QB player availability: which regular starters a team is missing (research features, 2026-11-29).

QBs are left to ``features.external`` (``qb_out`` / ``qb_epa``) and the backup-QB rating; nothing here touches
them. Pre-registered before the first scored run (``scripts/experiments/availability_backtest.py``), not tuned:

* **Regular**: a non-QB player whose snap share on his unit over the team's last ``LAST_GAMES`` = 4 games
  (games in the training history with ``label_available_at_utc < T``, crossing seasons) is >= ``REGULAR_SHARE``
  = 0.5. Snap counts come from nflverse participation (``data.nflverse_snaps``, 2016 on), never PFR.
* **Groups**: OL, WR, TE, RB, EDGE (DE / 3-4 OLB), IDL (DT / NT), LB (off-ball), CB, S
  (``data.nflverse_depth`` chart slot of the player that season).
* Per side and group ``<side>_<prefix>_<group>`` = sum of the snap shares of the missing regulars in the group
  (so a missing every-down LT counts ~1.0, a 60% WR3 0.6). ``<side>_<prefix>_ol2`` = 1 if two or more OL
  regulars are missing.

Two definitions of "missing", one per prefix:

``inj`` (injury report, known at T)
    listed Out or Doubtful on the team's injury report for the game's (season, week) with
    ``date_modified < T`` (rows without a timestamp count as available, as for ``qb_out``). Players placed on
    injured reserve during the week drop off the report and are not caught.
``miss`` (game day, known about 90 minutes before kickoff)
    the regular took no scrimmage snap for the team in this game. Stand-in for the inactive list, which nflverse
    does not keep for past seasons: it also catches IR moves, releases and trades since the last game, and it
    counts a regular who was active but never played (rare) as missing. NOT available at T = kickoff - 24 h, so
    a model using it describes what a pre-kickoff re-price could do, not the day-before price.

NaN when the team has no participation data in its window (before 2016) or, for ``inj``, no injury data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_market.data.games import franchise
from nfl_market.holdout import is_holdout
from nfl_market.models.folds import labelled, prediction_time, to_ns

LAST_GAMES = 4
REGULAR_SHARE = 0.5
OUT_STATUSES = ("Out", "Doubtful")
GROUPS: tuple[str, ...] = ("OL", "WR", "TE", "RB", "EDGE", "IDL", "LB", "CB", "S")
SIDE_COLS = tuple(f"{g.lower()}" for g in GROUPS) + ("ol2",)


def columns(prefix: str) -> tuple[str, ...]:
    return tuple(f"{s}_{prefix}_{c}" for s in ("home", "away") for c in SIDE_COLS)


INJ_COLUMNS = columns("inj")
MISS_COLUMNS = columns("miss")

_PANELS: dict | None = None


def default_panels() -> dict:
    """``snaps`` (data.nflverse_snaps) and ``injuries`` (data.nflverse_ext) panels, loaded once."""
    global _PANELS
    if _PANELS is None:
        from nfl_market.data.nflverse_ext import load_panels
        from nfl_market.data.nflverse_snaps import load_snaps

        _PANELS = {"snaps": load_snaps(), "injuries": load_panels()["injuries"]}
    return _PANELS


def set_panels(panels: dict | None) -> None:
    global _PANELS
    _PANELS = panels


class _Index:
    """Panel lookups that do not depend on the training history (built once per panels object)."""

    def __init__(self, panels: dict):
        s = panels["snaps"].copy()   # every player counts for "took a snap"; groups filter regulars only
        s["fr"] = franchise(s["team"]).astype(str)
        self.game_players: dict[tuple[str, str], dict] = {}
        for (gid, fr), d in s.groupby(["game_id", "fr"], sort=False):
            # per unit: team snaps; per player: (group, unit, snaps)
            ts = d.groupby("unit")["team_snaps"].first().to_dict()
            self.game_players[(gid, fr)] = {"team_snaps": ts, "players": dict(zip(
                d["gsis_id"], zip(d["group"], d["unit"], d["snaps"].astype(float))))}
        self.part_games = {k[0] for k in self.game_players}
        self.snap_seasons = set(s["season"].astype(int).unique().tolist())
        inj = panels["injuries"]
        self.inj_seasons = set(inj["season"].astype(int).unique().tolist())
        inj = inj[inj["report_status"].isin(OUT_STATUSES)]
        frs = franchise(inj["team"]).astype(str)
        dm = pd.to_datetime(inj["date_modified"], utc=True, errors="coerce")
        dm_ns = np.where(dm.isna(), np.iinfo("int64").min, to_ns(dm.fillna(pd.Timestamp(0, tz="UTC"))))
        self.inj: dict[tuple[int, int, str, str], int] = {}
        for se, w, fr, pid, t in zip(inj["season"].astype(int), inj["week"].astype(int), frs, inj["gsis_id"], dm_ns):
            key = (int(se), int(w), fr, pid)
            self.inj[key] = min(self.inj.get(key, np.iinfo("int64").max), int(t))


_INDEX: dict[int, _Index] = {}


def _index(panels: dict) -> _Index:
    k = id(panels)
    if k not in _INDEX:
        _INDEX.clear()
        _INDEX[k] = _Index(panels)
    return _INDEX[k]


class AvailabilityFeatures:
    """``INJ_COLUMNS`` and/or ``MISS_COLUMNS`` for game rows, bound to one training history."""

    def __init__(self, history: pd.DataFrame, panels: dict | None = None, prefixes: tuple[str, ...] = ("inj",)):
        panels = panels if panels is not None else default_panels()
        self.ix = _index(panels)
        self.prefixes = tuple(prefixes)
        hist = history.loc[labelled(history)]
        if len(hist) and is_holdout(hist["game_id"]).any():
            raise ValueError("AvailabilityFeatures: holdout games in history")
        side = pd.concat([pd.DataFrame({"game_id": hist["game_id"].to_numpy(), "fr": _fr(hist, s),
                                        "label": hist["label_available_at_utc"].to_numpy()}) for s in ("home", "away")])
        side = side.sort_values(["fr", "label", "game_id"])
        self.team_games = {fr: (to_ns(d["label"]), d["game_id"].to_numpy()) for fr, d in side.groupby("fr", sort=False)}
        self._reg_cache: dict = {}

    def regulars(self, fr: str, T: int) -> dict | None:
        """gsis_id -> (group, share) for the franchise's regulars at time T (None if no participation window)."""
        tg = self.team_games.get(fr)
        if tg is None:
            return None
        k = int(np.searchsorted(tg[0], T, side="left"))
        window = tuple(tg[1][max(k - LAST_GAMES, 0):k])
        if window in self._reg_cache:
            return self._reg_cache[window]
        recs = [self.ix.game_players.get((g, fr)) for g in window]
        recs = [r for r in recs if r is not None]
        if not recs:
            self._reg_cache[window] = None
            return None
        team = {"off": 0.0, "def": 0.0}
        snaps: dict[tuple[str, str], float] = {}
        grp: dict[str, str] = {}
        for r in recs:
            for u, n in r["team_snaps"].items():
                team[u] += float(n)
            for pid, (g, u, n) in r["players"].items():
                snaps[(pid, u)] = snaps.get((pid, u), 0.0) + n
                grp[pid] = g
        out = {}
        for (pid, u), n in snaps.items():
            sh = n / team[u] if team[u] > 0 else 0.0
            if grp[pid] in GROUPS and sh >= REGULAR_SHARE and sh > out.get(pid, ("", 0.0))[1]:
                out[pid] = (grp[pid], sh)
        self._reg_cache[window] = out
        return out

    def features(self, rows: pd.DataFrame) -> pd.DataFrame:
        T = to_ns(prediction_time(rows))
        seasons, weeks, gids = rows["season"].to_numpy(int), rows["week"].to_numpy(int), rows["game_id"].to_numpy()
        out = {}
        for side in ("home", "away"):
            frs = _fr(rows, side)
            for prefix in self.prefixes:
                cols = {c: np.full(len(rows), np.nan) for c in SIDE_COLS}
                for r in range(len(rows)):
                    reg = self.regulars(frs[r], int(T[r]))
                    if reg is None:
                        continue
                    if prefix == "inj":
                        if int(seasons[r]) not in self.ix.inj_seasons:
                            continue
                        missing = [p for p in reg if (t := self.ix.inj.get(
                            (int(seasons[r]), int(weeks[r]), frs[r], p))) is not None and t < T[r]]
                    else:
                        g = self.ix.game_players.get((gids[r], frs[r]))
                        if g is None:
                            continue
                        missing = [p for p in reg if p not in g["players"]]
                    vals = dict.fromkeys(SIDE_COLS, 0.0)
                    n_ol = 0
                    for p in missing:
                        grp, sh = reg[p]
                        vals[grp.lower()] += sh
                        n_ol += grp == "OL"
                    vals["ol2"] = float(n_ol >= 2)
                    for c in SIDE_COLS:
                        cols[c][r] = vals[c]
                out.update({f"{side}_{prefix}_{c}": v for c, v in cols.items()})
        want = [c for p in self.prefixes for c in columns(p)]
        return pd.DataFrame(out, index=rows.index)[want]


def _fr(games: pd.DataFrame, side: str) -> np.ndarray:
    col = f"{side}_franchise"
    s = games[col] if col in games.columns else franchise(games[f"{side}_team"])
    return s.astype(str).to_numpy()
