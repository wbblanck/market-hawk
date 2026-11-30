"""Score the pre-registered opening-line test (docs/methodology/preregistration_open_lines.md, 20261130-open-lines-01).

Inputs: the decrypted OddsPapi Pinnacle tick file from ``scripts/backfill_oddspapi.py`` and, optionally, decrypted
odds-capture exports (``--captures``) for the reconstructed-vs-captured close check. Runs in GitHub Actions only
(the decryption passphrase lives there). Writes aggregate results only: no line, price or limit of any single game
goes into the repo (vendor terms; the repo is public).

    python scripts/experiments/open_lines_test.py --ticks out/oddspapi/pinnacle_ticks_2026.jsonl.gz \
        --captures dec/captures --out docs/results/experiments/open_lines_2026.md
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.holdout import is_holdout
from nfl_market.markets.clv import line_clv
from nfl_market.markets.ticks import (
    close_at,
    close_implied_win_prob,
    clv_ev,
    main_line_at,
    open_time,
    orient,
)

EXPERIMENT_ID = "20261130-open-lines-01"
OPEN_LEAD = pd.Timedelta(days=6)
EDGE = 1.0
MIN_BETS = 60
B = 10_000
SEED = 20261130
ORIENT_TOL, ORIENT_MIN = 1.5, 0.80
NAIVE_WINDOW = 256
TARGET = {"spread": "pred_margin", "total": "pred_total"}


# ------------------------------------------------------------------ inputs
def load_ticks(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in gzip.open(path, "rt") if line.strip()]
    df = pd.DataFrame(rows)
    df["created_at_utc"] = pd.to_datetime(df["created_at_utc"], utc=True, format="ISO8601")
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df


def ridge_v2_open_predictions(games: pd.DataFrame) -> pd.DataFrame:
    """Frozen ridge_v2_open (scripts/experiments/anchor_oof.py): ridge_v2 with T = kickoff - 6 days, walk-forward
    on 2026 with weekly refits. 2025 is excluded by the loader and asserted here."""
    from nfl_market.models.ridge_model import ridge_v2
    from nfl_market.models.runner import run_walkforward

    g = games.copy()
    assert not is_holdout(g["game_id"]).any()
    g["prediction_time_utc"] = g["kickoff_utc"] - OPEN_LEAD
    m = ridge_v2()
    m.model_id = "ridge_v2_open"
    p = run_walkforward(g.reset_index(drop=True), [m], [2026])
    return p.set_index("game_id")[["pred_margin", "pred_total", "prediction_time_utc"]]


def naive_predictions(games: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """League-average home margin / total over the last 256 games whose result was available before T."""
    g = games.dropna(subset=["home_score"]).sort_values("label_available_at_utc")
    gm = (g.home_score - g.away_score).to_numpy(float)
    gt = (g.home_score + g.away_score).to_numpy(float)
    avail = g.label_available_at_utc.dt.tz_convert(None).to_numpy()
    out = {}
    for gid, tt in t.items():
        k = np.searchsorted(avail, pd.Timestamp(tt).tz_convert(None).to_datetime64(), side="left")
        out[gid] = (gm[max(0, k - NAIVE_WINDOW):k].mean(), gt[max(0, k - NAIVE_WINDOW):k].mean())
    return pd.DataFrame(out, index=["pred_margin", "pred_total"]).T


# ------------------------------------------------------------ orientation
def orientation(raw: pd.DataFrame, lines: pd.DataFrame) -> tuple[bool, dict]:
    nfl = lines.set_index("game_id")["spread_line"]
    res = {}
    for flag in (True, False):
        agree, n = 0, 0
        for gid, r in raw.groupby("game_id"):
            if gid not in nfl.index or not np.isfinite(nfl[gid]):
                continue
            ticks = orient(r, handicap_is_p1=flag)
            c = close_at(ticks, "spread", r["kickoff_utc"].iloc[0])
            if c.board is None:
                continue
            n += 1
            agree += abs(c.board.line - (-nfl[gid])) <= ORIENT_TOL
        res[flag] = (agree / n if n else 0.0, n)
    best = max(res, key=lambda f: res[f][0])
    return best, {"handicap_is_p1": {str(k): {"agree": round(float(v[0]), 3), "n": int(v[1])} for k, v in res.items()},
                  "chosen": bool(best), "passes": bool(res[best][0] >= ORIENT_MIN)}


# ------------------------------------------------------------------- rows
def game_rows(ticks: pd.DataFrame, kickoff: pd.Timestamp, preds: dict[str, pd.Series]) -> list[dict]:
    out = []
    for market in ("spread", "total"):
        op = open_time(ticks, market)
        close = close_at(ticks, market, kickoff)
        base = {"market": market, "open_utc": op, "close_missing": close.missing_reason,
                "close_line": close.board.line if close.board else np.nan,
                "close_limit": (close.board.limit_a if close.board else np.nan)}
        if op is None:
            out.append({**base, "bet_utc": None})
            continue
        t_bet = max(op, kickoff - OPEN_LEAD)
        if t_bet >= kickoff - pd.Timedelta(minutes=15):
            out.append({**base, "bet_utc": None})
            continue
        board = main_line_at(ticks, market, t_bet)
        base.update(bet_utc=t_bet, hours_before=(kickoff - t_bet).total_seconds() / 3600,
                    open_hours_before=(kickoff - op).total_seconds() / 3600,
                    bet_line=board.line if board else np.nan)
        for who, p in preds.items():
            row = dict(base, predictor=who)
            if board is None or close.board is None or not np.isfinite(p[TARGET[market]]):
                out.append(row)
                continue
            # spread: prediction is home margin; home line h implies market home margin -h
            mkt = -board.line if market == "spread" else board.line
            edge = p[TARGET[market]] - mkt
            if abs(edge) < EDGE:
                out.append(row)
                continue
            side_a = edge > 0     # home / over
            sel = ("home" if side_a else "away") if market == "spread" else ("over" if side_a else "under")
            if market == "spread":
                own_bet = board.line if side_a else -board.line
                own_close = close.board.line if side_a else -close.board.line
                lclv = line_clv(sel, own_bet, own_close, market="spread")
            else:
                lclv = line_clv(sel, board.line, close.board.line, market="total")
            pw = close_implied_win_prob(market, side_a, board.line, close.board)
            price = board.price(side_a)
            row.update(bet=True, selection=sel, edge=edge, line_clv=lclv, close_win_prob=pw, price=price,
                       clv_ev=clv_ev(pw, price), bet_fair=board.fair(side_a),
                       limit_at_bet=board.limit_a if side_a else board.limit_b,
                       key_number=market == "spread" and (abs(board.line) in (3.0, 7.0)
                                                          or abs(close.board.line) in (3.0, 7.0)))
            out.append(row)
    return out


# ------------------------------------------------------------------ stats
def week_boot(df: pd.DataFrame, cols: list[str], b: int = B, seed: int = SEED) -> dict[str, np.ndarray]:
    """Bootstrap means per column, resampling weeks; the same resampled weeks for every column."""
    rng = np.random.default_rng(seed)
    weeks = np.sort(df["week"].unique())
    idx = rng.integers(0, len(weeks), size=(b, len(weeks)))
    out = {}
    for c in cols:
        d = df.dropna(subset=[c])
        sums = d.groupby("week")[c].sum().reindex(weeks, fill_value=0.0).to_numpy()
        cnts = d.groupby("week")[c].count().reindex(weeks, fill_value=0).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c] = sums[idx].sum(1) / cnts[idx].sum(1)
    return out


def family_test(bets: pd.DataFrame, market: str) -> dict:
    m = bets[(bets.market == market) & (bets.predictor == "ridge_v2_open")]
    nv = bets[(bets.market == market) & (bets.predictor == "naive")]
    n = len(m)
    res = {"market": market, "bets": n, "naive_bets": len(nv)}
    if n == 0:
        return res | {"verdict": "insufficient data"}
    # one bootstrap over weeks for model CLV, naive CLV and model CLV-EV together
    weeks = np.sort(pd.concat([m.week, nv.week]).unique())
    rng = np.random.default_rng(SEED + (0 if market == "total" else 1))
    idx = rng.integers(0, len(weeks), size=(B, len(weeks)))

    def boot(d, col):
        sums = d.groupby("week")[col].sum().reindex(weeks, fill_value=0.0).to_numpy()
        cnts = d.groupby("week")[col].count().reindex(weeks, fill_value=0).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums[idx].sum(1) / cnts[idx].sum(1)

    bm, bn, be = boot(m, "line_clv"), boot(nv, "line_clv") if len(nv) else np.zeros(B), boot(m, "clv_ev")
    diff = bm - bn
    p_diff = float(np.mean(diff[np.isfinite(diff)] <= 0))
    p_ev = float(np.mean(be[np.isfinite(be)] <= 0))
    res.update(model_line_clv=m.line_clv.mean(), naive_line_clv=nv.line_clv.mean() if len(nv) else np.nan,
               diff=m.line_clv.mean() - (nv.line_clv.mean() if len(nv) else 0.0),
               diff_lo95=float(np.nanquantile(diff, 0.05)), p_diff=p_diff,
               clv_ev=m.clv_ev.mean(), clv_ev_lo95=float(np.nanquantile(be, 0.05)), p_ev=p_ev,
               beat_close_pct=100 * (m.line_clv > 0).mean(), worse_pct=100 * (m.line_clv < 0).mean(),
               p_family=max(p_diff, p_ev))
    return res


def holm(results: list[dict]) -> None:
    """Holm over the two families on each family's p (the larger of its two one-sided p-values)."""
    order = sorted(range(len(results)), key=lambda i: results[i].get("p_family", 1.0))
    k, alpha, stop = len(results), 0.05, False
    for rank, i in enumerate(order):
        r = results[i]
        thr = alpha / (k - rank)
        r["holm_threshold"] = thr
        if r["bets"] < MIN_BETS:
            r["verdict"] = "insufficient data"
            stop = True
            continue
        passed = (not stop) and r.get("p_family", 1.0) <= thr
        r["verdict"] = "pass" if passed else "fail"
        stop = stop or not passed


# ------------------------------------------------------------ captured close
def captured_close_check(captures: Path, games: pd.DataFrame, closes: pd.DataFrame) -> dict:
    """Compare reconstructed Pinnacle closes with our own captured Pinnacle closes (locked close rule)."""
    from nfl_market.config import ClosePolicy
    from nfl_market.markets.closing import select_close

    rows = []
    for f in sorted(captures.rglob("*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            rec = json.loads(line)
            if rec.get("table") == "quote_snapshots":
                rows.append(rec["row"])
    if not rows:
        return {"games": 0}
    q = pd.DataFrame(rows)
    q = q[q["book"].astype(str).str.lower().str.contains("pinnacle")]
    if q.empty:
        return {"games": 0, "note": "no Pinnacle quotes in captures"}
    ko = games.set_index("game_id")["kickoff_utc"]
    pol = ClosePolicy()
    out = []
    for (gid, market), _ in closes.groupby(["game_id", "market"]):
        if gid not in ko.index or gid not in set(q["event_id"]):
            continue
        sel = "home" if market == "spread" else "over"
        try:
            cr = select_close(q, ko[gid], pol, event_id=gid, market=market, selection=sel)
        except Exception:  # noqa: BLE001
            continue
        if cr.close_tier != "pinnacle" or cr.close_line is None:
            continue
        rec = closes[(closes.game_id == gid) & (closes.market == market)]["close_line"].iloc[0]
        if np.isfinite(rec):
            out.append({"market": market, "abs_diff": abs(cr.close_line - rec)})
    d = pd.DataFrame(out)
    if d.empty:
        return {"games": 0}
    return {"pairs": len(d), "exact_pct": round(float(100 * (d.abs_diff < 1e-9).mean()), 1),
            "within_half_pct": round(float(100 * (d.abs_diff <= 0.5).mean()), 1),
            "by_market": d.groupby("market").abs_diff.agg(["count", "mean"]).round(3).to_dict("index")}


# ---------------------------------------------------------------- report
def f(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def md(df: pd.DataFrame, nd: int = 2) -> str:
    if df.empty:
        return "(none)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f(v, nd) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--captures", default=None)
    ap.add_argument("--out", default="docs/results/experiments/open_lines_2026.md")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    raw = load_ticks(a.ticks)
    raw = raw[~is_holdout(raw["game_id"])]
    assert (raw["season"] == 2026).all(), "only 2026 games may be scored"
    games = load_games()
    lines = load_nflverse_lines()
    flag, orient_info = orientation(raw, lines)
    if not orient_info["passes"]:
        Path(a.out).write_text(f"# Opening-line test: STOPPED\n\nSpread orientation check failed: {orient_info}\n")
        print("orientation check failed", orient_info)
        return 3

    model = ridge_v2_open_predictions(games)
    played = games[games.season == 2026].dropna(subset=["home_score"]).set_index("game_id")
    naive = naive_predictions(games, (played["kickoff_utc"] - OPEN_LEAD))
    rows = []
    for gid, r in raw.groupby("game_id"):
        if gid not in played.index:
            continue
        ticks = orient(r, handicap_is_p1=flag)
        g = played.loc[gid]
        preds = {"ridge_v2_open": model.loc[gid], "naive": naive.loc[gid]}
        for row in game_rows(ticks, g["kickoff_utc"], preds):
            rows.append({"game_id": gid, "week": int(g["week"]), **row})
    df = pd.DataFrame(rows)
    bets = df[df.get("bet", pd.Series(False, index=df.index)).fillna(False).astype(bool)].copy()
    results = [family_test(bets, "total"), family_test(bets, "spread")]
    holm(results)
    for r in results:
        r["id"] = "P1" if r["market"] == "total" else "P2"

    closes = df.drop_duplicates(["game_id", "market"])[["game_id", "market", "close_line", "close_missing"]]
    cap = captured_close_check(Path(a.captures), games, closes) if a.captures else {"games": 0}

    # descriptive tables
    per = []
    for (mk, who), d in bets.groupby(["market", "predictor"]):
        y = played.reindex(d.game_id)
        actual = ((y.home_score - y.away_score) if mk == "spread" else (y.home_score + y.away_score)).to_numpy()
        line = d.bet_line.to_numpy()
        res = np.sign(actual + line) if mk == "spread" else np.sign(actual - line)
        res = res * np.where(d.selection.isin(["home", "over"]), 1, -1)
        pnl = np.where(res > 0, d.price - 1, np.where(res < 0, -1.0, 0.0))
        per.append({"market": mk, "predictor": who, "bets": len(d),
                    "W-L-P": f"{int((res > 0).sum())}-{int((res < 0).sum())}-{int((res == 0).sum())}",
                    "ROI% at bet price": 100 * pnl.mean(), "line CLV": d.line_clv.mean(),
                    "CLV-EV%": 100 * d.clv_ev.mean(), "median hrs before KO": d.hours_before.median(),
                    "median limit at bet": d.limit_at_bet.median(), "key-number spreads": int(d.key_number.sum())})
    timing = df.drop_duplicates(["game_id", "market"]).groupby("market").agg(
        games=("game_id", "count"), open_found=("open_utc", lambda s: s.notna().sum()),
        median_open_hours=("open_hours_before", "median"), close_missing=("close_missing", lambda s: s.notna().sum()),
        median_close_limit=("close_limit", "median"))

    L = ["# Opening-line test against the Pinnacle close (2026)\n",
         f"Experiment `{EXPERIMENT_ID}`, pre-registered in "
         "[preregistration_open_lines.md](../../methodology/preregistration_open_lines.md) before any 2026 Pinnacle "
         f"history was read. Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by "
         "`scripts/experiments/open_lines_test.py` in GitHub Actions. Aggregates only: no single game's line, price "
         "or limit is published (vendor terms).\n",
         f"Games scored: {df.game_id.nunique()} settled 2026 games with Pinnacle history (weeks "
         f"{df.week.min()}-{df.week.max()}). 2025 holdout: not read.\n",
         "## Verdict\n",
         "| id | market | bets | model line CLV | naive line CLV | model - naive [one-sided 95% lower] | "
         "CLV-EV % [one-sided 95% lower] | beat / worse than close % | Holm threshold | family p | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['id']} | {r['market']} | {r['bets']} | {f(r.get('model_line_clv'))} | "
                 f"{f(r.get('naive_line_clv'))} | {f(r.get('diff'))} [{f(r.get('diff_lo95'))}] | "
                 f"{f(100 * r['clv_ev'] if 'clv_ev' in r else None)} [{f(100 * r['clv_ev_lo95'] if 'clv_ev_lo95' in r else None)}] | "
                 f"{f(r.get('beat_close_pct'), 0)} / {f(r.get('worse_pct'), 0)} | {f(r.get('holm_threshold'), 3)} | "
                 f"{f(r.get('p_family'), 4)} | **{r['verdict']}** |")
    L += ["", "Pass rule: both one-sided 95% lower bounds above 0 (Holm over P1/P2), at least 60 bets. "
          "Line CLV in points, positive = beat the close. CLV-EV = expected return per unit at the price taken, "
          "if the close is right.\n",
          "## Results by predictor (descriptive)\n", md(pd.DataFrame(per)), "",
          "## Timing, closes and limits\n", md(timing.reset_index(), 1), "",
          f"Spread orientation check: {orient_info}\n",
          f"Reconstructed vs captured Pinnacle closes (games both cover): {cap}\n"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    summary = {"results": results, "orientation": orient_info, "captured_check": cap,
               "games": int(df.game_id.nunique())}
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({r["id"]: r["verdict"] for r in results}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
