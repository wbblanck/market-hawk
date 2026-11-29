"""Out-of-sample check of a lead from availability_backtest.py: does the close under-price game-day absences?

POST HOC (2026-11-29). ``availability_backtest.md`` found, on 2017-2024 test games, that the line's miss
(margin - spread_line) moves about -0.5 points per 1.0 of missing regular snap share on each unit when the
absences are measured on game day (regulars who took no snap). That was one of several regressions, so it is a
lead, not a result. This script asks the betting question directly and out of sample:

    adjusted line = close + b . (off_diff, def_diff)

with ``b`` fitted by OLS of (margin - close) on the home-minus-away missing snap share by unit, using only
seasons before the test season (expanding window, first test season 2018). Scored on the test season: slope of
(margin - close) on the adjustment, and ATS hit rate of betting the side the adjustment favours when
|adjustment| >= 0.5 / 1.0 point (pushes excluded). No vig: break-even at -110 is 52.4%.

Three absence definitions (``features.availability``):
* ``inj``    Out/Doubtful on the injury report before T (known the day before)
* ``miss``   regular took no snap (stand-in for the inactive list; also counts active players who never played)
* ``inact``  ``miss`` and not ACT on the nflverse weekly roster for that week (INA, RES, CUT, ...): closer to the
             real inactive list. Seasons whose roster has no INA status (2017-2018) are dropped.

Lines: nflverse ``spread_line`` (close-like, 2017-2024) and SBRO close (2017-2021). 2025 never read.

    python scripts/experiments/availability_close_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from availability_backtest import DEF, OFF, ols  # noqa: E402

from nfl_market.data.games import franchise, load_games, load_nflverse_lines  # noqa: E402
from nfl_market.features.availability import AvailabilityFeatures  # noqa: E402
from nfl_market.models.folds import prediction_time, to_ns  # noqa: E402

ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{season}.parquet"
ROSTER_DIR = ROOT / "data" / "raw" / "nflverse_rosters"
SBRO = ROOT / "data" / "raw" / "external" / "sbro_lines.csv"
OUT_MD = ROOT / "docs" / "results" / "experiments" / "availability_close_check.md"
SEASONS = list(range(2017, 2025))


def roster_status(season: int) -> pd.Series | None:
    """(week, gsis_id) -> weekly roster status, or None if the season has no INA status."""
    ROSTER_DIR.mkdir(parents=True, exist_ok=True)
    p = ROSTER_DIR / f"roster_weekly_{season}.parquet"
    if not p.exists():
        import httpx

        r = httpx.get(ROSTER_URL.format(season=season), follow_redirects=True, timeout=300)
        r.raise_for_status()
        p.write_bytes(r.content)
    r = pd.read_parquet(p, columns=["week", "gsis_id", "status", "game_type"])
    if not r["status"].eq("INA").any():
        return None
    return r.drop_duplicates(["week", "gsis_id"]).set_index(["week", "gsis_id"])["status"]


def absences(games: pd.DataFrame) -> pd.DataFrame:
    """Home-minus-away missing regular snap share by unit, for inj / miss / inact."""
    av = AvailabilityFeatures(games, prefixes=("inj", "miss"))
    f = av.features(games)
    out = pd.DataFrame(index=games.index)
    for p in ("inj", "miss"):
        for unit, grp in (("off", OFF), ("def", DEF)):
            out[f"{p}_{unit}"] = (f[[f"home_{p}_{g}" for g in grp]].sum(axis=1, min_count=1)
                                  - f[[f"away_{p}_{g}" for g in grp]].sum(axis=1, min_count=1))
    # inact: recompute with roster status
    T = to_ns(prediction_time(games))
    status = {s: roster_status(s) for s in games["season"].unique()}
    vals = {f"inact_{u}": np.full(len(games), np.nan) for u in ("off", "def")}
    unit_of = {g.upper(): "off" for g in OFF} | {g.upper(): "def" for g in DEF}
    for r, (_, x) in enumerate(games.iterrows()):
        st = status.get(x["season"])
        if st is None:
            continue
        tot = {"off": 0.0, "def": 0.0}
        ok = True
        for side, sign in (("home", 1.0), ("away", -1.0)):
            fr = str(franchise(pd.Series([x[f"{side}_team"]]))[0])
            reg = av.regulars(fr, int(T[r]))
            gp = av.ix.game_players.get((x["game_id"], fr))
            if reg is None or gp is None:
                ok = False
                break
            for pid, (grp, sh) in reg.items():
                if pid not in gp["players"] and st.get((x["week"], pid), "NA") != "ACT":
                    tot[unit_of[grp]] += sign * sh
        if ok:
            vals["inact_off"][r], vals["inact_def"][r] = tot["off"], tot["def"]
    for k, v in vals.items():
        out[k] = v
    return out


def walk_forward(d: pd.DataFrame, line_col: str, prefix: str) -> dict:
    """Expanding-window OLS of (margin - line) on the prefix's unit diffs; score each later season."""
    xs = [f"{prefix}_off", f"{prefix}_def"]
    d = d.dropna(subset=xs + [line_col, "margin"]).copy()
    d["miss_line"] = d["margin"] - d[line_col]
    seasons = sorted(d["season"].unique())
    parts = []
    for s in seasons[1:]:
        tr, te = d[d.season < s], d[d.season == s]
        if len(tr) < 200 or not len(te):
            continue
        b = ols(tr["miss_line"].to_numpy(float), tr[xs].to_numpy(float))[0]
        parts.append(te.assign(adj=b[1] * te[xs[0]] + b[2] * te[xs[1]], b_off=b[1], b_def=b[2]))
    if not parts:
        return {}
    o = pd.concat(parts)
    beta, se = ols(o["miss_line"].to_numpy(float), o[["adj"]].to_numpy(float))
    row = {"line": line_col, "absences": prefix, "test seasons": f"{int(o.season.min())}-{int(o.season.max())}",
           "games": len(o), "slope": beta[1], "slope_se": se[1], "t": beta[1] / se[1],
           "last b_off": o["b_off"].iloc[-1], "last b_def": o["b_def"].iloc[-1]}
    for thr in (0.5, 1.0):
        sel = (o["adj"].abs() >= thr) & (o["miss_line"] != 0)
        k = int((np.sign(o["adj"]) == np.sign(o["miss_line"]))[sel].sum())
        n = int(sel.sum())
        row[f"bets |adj|>={thr}"] = n
        row[f"hit |adj|>={thr}"] = k / n if n else np.nan
        row[f"p |adj|>={thr}"] = binomtest(k, n, 0.5).pvalue if n else np.nan
    return row


def main():
    games = load_games()
    games = games[games.season.isin(SEASONS) & games.home_score.notna()].reset_index(drop=True)
    ab = absences(games)
    d = pd.concat([games[["game_id", "season", "week"]], ab], axis=1)
    d["margin"] = games["home_score"] - games["away_score"]
    d = d.merge(load_nflverse_lines()[["game_id", "spread_line"]], on="game_id", how="left")
    if SBRO.exists():
        sb = pd.read_csv(SBRO)
        sb = sb[sb.close_status == "ok"][["game_id", "close_home_spread"]]
        d = d.merge(sb, on="game_id", how="left")
        d["sbro_close"] = -d["close_home_spread"]   # to nflverse sign: + = home favoured
    rows = []
    for line in ("spread_line", "sbro_close"):
        if line not in d:
            continue
        for p in ("inj", "miss", "inact"):
            r = walk_forward(d, line, p)
            if r:
                rows.append(r)
    res = pd.DataFrame(rows)
    from availability_backtest import md

    cov = d[["inact_off"]].notna().groupby(d.season).mean().round(2)["inact_off"].to_dict()
    text = [
        "# Does the close under-price game-day absences? (post hoc, out of sample)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by"
        " `python scripts/experiments/availability_close_check.py`. Method in the script docstring. 2025 not read.",
        "", f"Share of games with the `inact` definition by season: {cov}", "",
        md(res), "",
    ]
    OUT_MD.write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
