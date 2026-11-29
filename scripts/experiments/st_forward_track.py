"""Forward test of the special-teams edge on 2026 games (experiment 20261129-st-forward-01).

Registered in ``docs/methodology/experiment_log.md`` before any 2026 game was scored. Nothing here may change
after that: the feature (``nfl_market.features.drives`` net special-teams EWMA), the fixed scale (2015-2024 sd
1.665 EPA per game), the target (home margin minus home spread line) and the primary test (OLS slope, HC0 se,
one-sided t >= 1.645, scored once after the Super Bowl). Interim weekly reports are descriptive only.

Lines: (a) nflverse ``spread_line`` (close-like, capture time unknown) for every game; (b) optionally our own
captured close, from a CSV with columns ``game_id, close_home_spread[, tier]`` (``--closes``). Captures are
encrypted on the ``market-data`` branch, so (b) is built where ``CAPTURE_PASSPHRASE`` is available
(``scripts/import_captures.py``, then ``markets.closing.select_close``) and passed in. nflverse spread_line and
our close use the same sign: positive = home favoured.

2025 is the locked holdout and is never read; 2026 features carry form from 2024 and 2026 games only.

    python scripts/experiments/st_forward_track.py --refresh            # refresh games.csv and 2026 pbp first
    python scripts/experiments/st_forward_track.py --closes closes.csv  # also score our own closes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import download_games, load_games, load_nflverse_lines
from nfl_market.data.nflverse_drives import download as download_drives
from nfl_market.data.nflverse_drives import load_drive_panel
from nfl_market.features.drives import DriveFeatures

SEASON = 2026
SD = 1.665           # fixed: sd of the home-minus-away edge on 2015-2024 test games
ALPHA_T = 1.645      # one-sided 5%
BREAKEVEN = 0.524    # -110 both sides
OUT_MD = ROOT / "docs" / "results" / "experiments" / "st_forward_2026.md"
OUT_CSV = ROOT / "data" / "processed" / "st_forward_2026_games.csv"  # game-level, gitignored


def slope(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))
    return float(beta[1]), float(se[1])


def score(df: pd.DataFrame, line: str) -> dict:
    d = df[df[line].notna() & df["margin"].notna()]
    y = (d["margin"] - d[line]).to_numpy(float)
    x = d["edge_sd"].to_numpy(float)
    out = {"line": line, "n": len(d)}
    if len(d) < 10:
        return out
    b, se = slope(y, x)
    out.update(slope_pts_per_sd=b, se=se, t=b / se, p_one_sided=float(1 - norm.cdf(b / se)))
    sel = (np.abs(x) >= 1.0) & (y != 0)
    k, n = int((np.sign(x[sel]) == np.sign(y[sel])).sum()), int(sel.sum())
    out.update({"ats_n_(|edge|>=1sd)": n, "ats_hit": k / n if n else np.nan,
                "ats_p_vs_52.4%": binomtest(k, n, BREAKEVEN, alternative="greater").pvalue if n else np.nan})
    return out


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.3f}"
    return str(v)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def build(closes: Path | None) -> pd.DataFrame:
    games = load_games()
    games = games[games["season"] <= SEASON].reset_index(drop=True)
    test = games[games["season"] == SEASON]
    f = DriveFeatures(games, load_drive_panel()).features(test)  # only games labelled before each row's T
    lines = load_nflverse_lines()[["game_id", "spread_line"]]
    out = test[["game_id", "week", "game_type", "home_team", "away_team", "home_score", "away_score"]].copy()
    out["edge_epa"] = (f["home_st_net_ewm"] - f["away_st_net_ewm"]).to_numpy()
    out["edge_sd"] = out["edge_epa"] / SD
    out["margin"] = out["home_score"] - out["away_score"]
    out = out.merge(lines, on="game_id", how="left")
    if closes is not None:
        c = pd.read_csv(closes)
        out = out.merge(c.rename(columns={"close_home_spread": "own_close"}), on="game_id", how="left")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download games.csv and the 2026 play-by-play")
    ap.add_argument("--closes", type=Path, default=None, help="CSV game_id, close_home_spread[, tier]")
    args = ap.parse_args()
    if args.refresh:
        download_games(refresh=True)
        download_drives(SEASON, refresh_seasons=(SEASON,))
    df = build(args.closes)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    played = df[df["margin"].notna()]
    res = [score(played, "spread_line")]
    if "own_close" in df.columns:
        res.append(score(played, "own_close"))
    weekly = []
    for w, d in played.groupby("week"):
        d = d[d["spread_line"].notna()]
        sel = (d["edge_sd"].abs() >= 1.0) & (d["margin"] != d["spread_line"])
        k = int((np.sign(d.loc[sel, "edge_sd"]) == np.sign(d.loc[sel, "margin"] - d.loc[sel, "spread_line"])).sum())
        weekly.append({"week": int(w), "games": len(d), "games_|edge|>=1sd": int(sel.sum()), "better_st_covered": k,
                       "mean_resid_x_sign": float(np.mean(np.sign(d["edge_sd"]) * (d["margin"] - d["spread_line"])))})
    ko = load_games().set_index("game_id")["kickoff_utc"]
    now = pd.Timestamp.now(tz="UTC")
    soon = df["game_id"].map(ko).between(now, now + pd.Timedelta(days=8))
    upcoming = df[df["margin"].isna() & df["edge_sd"].notna() & soon.to_numpy()]
    big = upcoming[upcoming["edge_sd"].abs() >= 1.0].copy()
    big["better_st_side"] = np.where(big["edge_sd"] > 0, big["home_team"], big["away_team"])
    lines = [
        "# Special-teams edge: 2026 forward test (experiment 20261129-st-forward-01)", "",
        f"Updated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/st_forward_track.py`."
        f" {len(played)} of {len(df)} {SEASON} games played.", "",
        "Preregistered in `docs/methodology/experiment_log.md`: edge = home minus away net special-teams EPA"
        f" EWMA at T = kickoff - 24h, in units of the fixed 2015-2024 sd ({SD} EPA per game). Primary test, scored"
        " once after the Super Bowl: slope of (home margin - spread line) on the edge > 0 with one-sided t >= 1.645."
        " Expected from 2015-2024: +0.64 pts per sd; one season has about 21% power, so this is a first look, not a"
        " verdict. Interim numbers below are descriptive only and do not change the plan.", "",
        "## To date", "", md(pd.DataFrame(res)), "",
        "## By week (nflverse line)", "", md(pd.DataFrame(weekly)), "",
        "`mean_resid_x_sign` = average points by which the better-special-teams side beat the spread.", "",
        "## Games in the next 8 days with |edge| >= 1 sd (not bets)", "",
        md(big[["game_id", "week", "better_st_side", "edge_sd", "spread_line"]]) if len(big) else "None listed yet.", "",
        "Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0. Game-level rows are written to"
        " `data/processed/st_forward_2026_games.csv` (not committed).", "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))
    print("\n".join(lines[6:9]))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
