"""Keep the picks page's "How the models compare" 2026 numbers current as each NFL week finishes (Will, 2026-12-22).

``docs/results/model_scorecard.csv`` holds every model's 2021-24 record and its 2026 weeks 1-13 record (a one-off backtest of
finished games). From week 14 on, the models' numbers are saved before every kickoff by ``shadow_track.py`` (the "shadow ledger").
This module scores those saved numbers on the finished games and adds them to the weeks 1-13 rows, so the 2026 charts and the table
grow by one week each time a week finishes.

Rules (the same as the weeks 1-13 rows, so the two parts add up):
  * the bet is 1 unit on the model's side of the **nflverse** closing line at the nflverse price (-110 if missing), every game,
    no minimum edge, pushes refunded; a model that equals the line gets no bet on that game;
  * average miss is the mean absolute error of the predicted margin and total against the final score;
  * a week is counted only when every game of that week is final, so every model is compared on the same games;
  * the numbers come from the saved pre-kickoff predictions, never from a refit after the fact, with one labelled exception:
    models added to the list on 2026-12-22 (``LATE_MODELS``) had nothing saved for weeks 14-15, so those weeks come from their backtest
    (``docs/results/shadow_backfill_2026.csv``) and the page says so. A saved number always wins. 2025 is never read.

The Model race tab scores the same saved numbers against the DraftKings line shown on the page instead, so its live columns differ a little.
"""
from __future__ import annotations

import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import pandas as pd

from nfl_market.markets.bet_log import pnl_units, settle

SC_START = "<!--scorecard-start-->"
SC_END = "<!--scorecard-end-->"
BASE_CSV = ROOT / "docs" / "results" / "model_scorecard.csv"
SEASON = 2026
BASE_LAST_WEEK = 13  # weeks 1-13 are already in model_scorecard.csv
BACKFILL_CSV = ROOT / "docs" / "results" / "shadow_backfill_2026.csv"
LATE_MODELS = ("tft_v1", "xgb_v3_huber_35")  # added 2026-12-22; weeks 14-15 are a backtest
NO_TOTAL = {"kalman_gs_v1"}  # gives a margin only


def _week(gid: str) -> int:
    return int(gid.split("_")[1])


def complete_weeks(games: pd.DataFrame, first_week: int = BASE_LAST_WEEK + 1) -> list[int]:
    """Weeks of the season (from ``first_week``) in which every game has a final score."""
    g = games[(games.season == SEASON) & (games.week >= first_week)]
    if g.empty:
        return []
    done = g.groupby("week").apply(lambda x: bool(x.home_score.notna().all() and x.away_score.notna().all()), include_groups=False)
    return sorted(int(w) for w, ok in done.items() if ok)


def _odds(v) -> int:
    return -110 if v is None or pd.isna(v) else int(v)


def score_games(preds: dict[str, dict], games: pd.DataFrame, weeks: list[int]) -> pd.DataFrame:
    """One row per (model, game, kind) bet and one per (model, game) error, for the finished ``weeks`` of 2026.

    ``preds``: game_id -> {model: {"margin": .., "total": ..}} (the saved pre-kickoff numbers). ``games``: the nflverse games table.
    Returns a tidy frame with columns model, game_id, kind ('spread'|'total'), units, result, err ('margin'|'total' absolute miss).
    """
    g = games[(games.season == SEASON) & games.week.isin(weeks) & games.home_score.notna() & games.spread_line.notna() & games.total_line.notna()]
    g = g.set_index("game_id")
    out = []
    for gid, models in preds.items():
        if gid not in g.index:
            continue
        r = g.loc[gid]
        margin, total = float(r.home_score - r.away_score), float(r.home_score + r.away_score)
        sl, tl = float(r.spread_line), float(r.total_line)  # nflverse spread_line: positive = home favoured
        allm = dict(models)
        allm["nflverse_line"] = {"margin": sl, "total": tl}
        for m, p in allm.items():
            pm, pt = p.get("margin"), p.get("total")
            if pm is not None and not pd.isna(pm):
                out.append(dict(model=m, game_id=gid, kind="margin_err", units=np.nan, result=None, err=abs(float(pm) - margin)))
                if m != "nflverse_line" and not math.isclose(pm, sl):
                    sel = "home" if pm > sl else "away"
                    odds = _odds(r.home_spread_odds if sel == "home" else r.away_spread_odds)
                    res = settle("spread", sel, -sl if sel == "home" else sl, margin, total)
                    out.append(dict(model=m, game_id=gid, kind="spread", units=pnl_units(res, 1.0, odds), result=res, err=np.nan))
            if m not in NO_TOTAL and pt is not None and not pd.isna(pt):
                out.append(dict(model=m, game_id=gid, kind="total_err", units=np.nan, result=None, err=abs(float(pt) - total)))
                if m != "nflverse_line" and not math.isclose(pt, tl):
                    sel = "over" if pt > tl else "under"
                    odds = _odds(r.over_odds if sel == "over" else r.under_odds)
                    res = settle("total", sel, tl, margin, total)
                    out.append(dict(model=m, game_id=gid, kind="total", units=pnl_units(res, 1.0, odds), result=res, err=np.nan))
    return pd.DataFrame(out)


def merge_2026(base: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Add the newly scored games to the 2026 rows of the weeks 1-13 scorecard (``base`` = model_scorecard.csv)."""
    d = base.copy()
    if scored.empty:
        return d
    for m, s in scored.groupby("model"):
        idx = d.index[(d.model == m) & (d.period == "y2026")]
        if len(idx) == 0:
            continue
        i = idx[0]
        n0 = int(d.at[i, "n"])
        # average miss: combine as a weighted mean
        for col, kind in (("mae_margin", "margin_err"), ("mae_total", "total_err")):
            e = s[s.kind == kind].err
            if len(e) and not pd.isna(d.at[i, col]):
                d.at[i, col] = round((d.at[i, col] * n0 + float(e.sum())) / (n0 + len(e)), 4)
        # records: add W-L-P; ROI is units per bet (pushes count as bets with 0 units), as in the weeks 1-13 rows
        for kind in ("spread", "total"):
            b = s[s.kind == kind]
            if b.empty or pd.isna(d.at[i, f"{kind}_w"]):
                continue
            w0, l0, p0 = (int(d.at[i, f"{kind}_{c}"]) for c in "wlp")
            n_b0 = w0 + l0 + p0
            units0 = float(d.at[i, f"{kind}_roi"]) / 100.0 * n_b0
            w, l, p = int((b.result == "win").sum()), int((b.result == "loss").sum()), int((b.result == "push").sum())
            units = units0 + float(b.units.sum())
            d.at[i, f"{kind}_w"], d.at[i, f"{kind}_l"], d.at[i, f"{kind}_p"] = w0 + w, l0 + l, p0 + p
            d.at[i, f"{kind}_roi"] = round(100.0 * units / (n_b0 + len(b)), 3)
        d.at[i, "n"] = n0 + s.game_id.nunique()
    return d


def add_backfill(preds: dict[str, dict], csv: Path = BACKFILL_CSV) -> dict[str, dict]:
    """``preds`` plus the backtested numbers of the models added late, only where a model has no saved number for that game."""
    if not Path(csv).exists():
        return preds
    out = {g: dict(m) for g, m in preds.items()}
    for r in pd.read_csv(csv).itertuples(index=False):
        if r.game_id in out and r.model not in out[r.game_id]:
            out[r.game_id][r.model] = {"margin": r.margin, "total": r.total}
    return out


def live_scorecard(shadow_dir: str | Path, games: pd.DataFrame, base_csv: Path = BASE_CSV) -> tuple[pd.DataFrame, int]:
    """(scorecard with 2026 updated through the last complete week, that last week). With no new weeks it is the base unchanged."""
    import shadow_results as sr

    base = pd.read_csv(base_csv)
    weeks = complete_weeks(games)
    if not weeks or not Path(shadow_dir).is_dir():
        return base, BASE_LAST_WEEK
    # only the unbroken run of weeks after week 13 (a gap would make "weeks 1 to N" untrue)
    run, w = [], BASE_LAST_WEEK + 1
    while w in weeks:
        run.append(w)
        w += 1
    if not run:
        return base, BASE_LAST_WEEK
    allshadow = {gid: p for gid, p in sr.load_shadow(shadow_dir).items() if gid.startswith(f"{SEASON}_")}
    # every game of a week must have saved numbers, or the models would be compared on different games
    have = []
    for w in run:
        ids = set(games[(games.season == SEASON) & (games.week == w)].game_id)
        if not ids <= set(allshadow):
            break
        have.append(w)
    if not have:
        return base, BASE_LAST_WEEK
    shadow = {gid: p for gid, p in allshadow.items() if _week(gid) in have}
    return merge_2026(base, score_games(add_backfill(shadow), games, have)), have[-1]


def merged_csv(shadow_dir: str | Path, games: pd.DataFrame) -> tuple[str, int]:
    d, last = live_scorecard(shadow_dir, games)
    buf = io.StringIO()
    d.to_csv(buf, index=False)
    return buf.getvalue(), last


def scorecard_section(shadow_dir: str | Path, games: pd.DataFrame) -> str:
    """The whole "How the models compare" section, wrapped in markers so the nightly results run can replace it."""
    import picks_theme

    text, last = merged_csv(shadow_dir, games)
    return SC_START + picks_theme.model_scorecard_html(text, last_week=last) + SC_END


def replace_section(page: str, section: str) -> str:
    """Swap the scorecard in a published page for ``section``: between the markers, or (an older page) the bare section."""
    import re

    if SC_START in page:
        return re.sub(re.escape(SC_START) + ".*?" + re.escape(SC_END), lambda m: section, page, flags=re.S)
    return re.sub(r'<section aria-labelledby="sc">.*?</section>', lambda m: section, page, count=1, flags=re.S)


def main(argv=None) -> int:
    import argparse

    from nfl_market.data.games import download_games

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shadow-dir", default="/mnt/project-files/market-hawk/picks/shadow")
    a = ap.parse_args(argv)
    games = pd.read_csv(download_games(refresh=True))
    d, last = live_scorecard(a.shadow_dir, games)
    x = d[d.period == "y2026"].set_index("model")
    print(f"2026 weeks 1 to {last}; games per model: {int(x.n.max())}")
    for m in ("ridge_v3", "blend_rx3", "tabpfn_v2_wk", "xgb_v3_huber", "nflverse_line"):
        r = x.loc[m]
        print(f"{m:14s} spread {r.spread_w:.0f}-{r.spread_l:.0f}-{r.spread_p:.0f}  total {r.total_w:.0f}-{r.total_l:.0f}-{r.total_p:.0f}  miss {r.mae_margin:.2f}/{r.mae_total:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
