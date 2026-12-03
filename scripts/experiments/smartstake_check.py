"""Cross-check the OddsPapi Pinnacle history against SmartStake/nfl-mainlines.

Pre-registered in docs/methodology/preregistration_hf_review.md (20261202-smartstake-01), section C. Runs in GitHub
Actions only (the OddsPapi ticks are encrypted; the passphrase is a Actions secret). Writes aggregates only: no
single game's line, price or limit is published (vendor terms; the repo is public).

    python scripts/experiments/smartstake_check.py --ticks dec/ticks.jsonl.gz --smartstake ss/ \
        --out docs/results/experiments/smartstake_check.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from open_lines_test import (  # noqa: E402
    OPEN_LEAD,
    game_rows,
    load_ticks,
    orientation,
    ridge_v2_open_predictions,
)

from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402
from nfl_market.holdout import is_holdout  # noqa: E402
from nfl_market.markets.clv import line_clv  # noqa: E402
from nfl_market.markets.ticks import SIDES, board_at, close_at, main_line_at, orient  # noqa: E402

NICK = {"cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR", "bears": "CHI",
        "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB",
        "texans": "HOU", "colts": "IND", "jaguars": "JAX", "chiefs": "KC", "raiders": "LV", "chargers": "LAC",
        "rams": "LA", "dolphins": "MIA", "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG",
        "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "49ers": "SF", "seahawks": "SEA", "buccaneers": "TB",
        "titans": "TEN", "commanders": "WAS"}
BOOKS = ("pinnacle", "bookmaker", "draftkings", "fanduel")
PASS_LINE, PASS_GAP_PP = 0.95, 0.5
TOTAL_B_RULE = "same"
MOVE_PP, GRID_MIN, GRID_HOURS = 1.5, 5, 6


def abbr(name: str) -> str | None:
    n = str(name).strip().lower()
    for nick, ab in NICK.items():
        if re.search(rf"\b{re.escape(nick)}\b", n):
            return ab
    return None


def load_smartstake(root: Path) -> pd.DataFrame:
    """Spread and total rows of the four books of interest (Pinnacle first), via duckdb so memory stays small."""
    import duckdb

    files = sorted(str(p) for p in root.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root}")
    con = duckdb.connect()
    books = ",".join(f"'{b}'" for b in BOOKS)
    base = (f"SELECT matchKey, market, lower(book) AS book, side, line, ts, start_ms, home, away, eff, del, mx "
            f"FROM read_parquet({files!r}, hive_partitioning=true) "
            f"WHERE market IN ('Spread','Total Points') AND lower(book) IN ({books})")
    df = con.execute(base).df()
    # keep non-Pinnacle rows only for lines Pinnacle offered in the same game and market (drops most alternates)
    pin = df[df.book == "pinnacle"][["matchKey", "market", "line"]].drop_duplicates()
    other = df[df.book != "pinnacle"].merge(pin, on=["matchKey", "market", "line"])
    return pd.concat([df[df.book == "pinnacle"], other], ignore_index=True)


def b_line_sign(ss: pd.DataFrame) -> int:
    """+1 if side B rows of a spread carry the home spread (same as side A), -1 if they carry the away line."""
    p = ss[(ss.book == "pinnacle") & (ss.market == "Spread")]
    a = p[p.side == "A"].groupby("matchKey")["line"].apply(set)
    b = p[p.side == "B"].groupby("matchKey")["line"].apply(set)
    same = neg = 0
    for k in a.index.intersection(b.index):
        same += len(a[k] & b[k])
        neg += len(a[k] & {-x for x in b[k]})
    return 1 if same >= neg else -1


def total_diag(ss: pd.DataFrame) -> dict:
    """Aggregate diagnostics of how Pinnacle totals are encoded (no per-game values)."""
    p = ss[(ss.book == "pinnacle") & (ss.market == "Total Points")]
    out = {"rows": int(len(p)), "sides": {str(k): int(v) for k, v in p.side.value_counts().items()}}
    for side, g in p.groupby("side"):
        ln = g["line"]
        out[f"line_{side}"] = {"nan": int(ln.isna().sum()), "zero": int((ln == 0).sum()), "neg": int((ln < 0).sum()),
                               "min": float(ln.min()), "max": float(ln.max()),
                               "half_integer_share": round(float(((ln * 2) % 2 == 1).mean()), 3)}
    a = p[p.side == "A"].groupby("matchKey")["line"].apply(set)
    b = p[p.side != "A"].groupby("matchKey")["line"].apply(set)
    keys = a.index.intersection(b.index)
    out["matchkeys_with_both_sides"] = int(len(keys))
    out["shared_line_values"] = int(sum(len(a[k] & b[k]) for k in keys))
    out["shared_line_values_if_B_negated"] = int(sum(len(a[k] & {-x for x in b[k]}) for k in keys))
    return out


def to_ticks(ss: pd.DataFrame, gmap: dict, sign_b: int) -> pd.DataFrame:
    d = ss[ss.matchKey.isin(gmap)].copy()
    d["game_id"] = d.matchKey.map(gmap)
    sp = d.market.eq("Spread")
    d["market"] = np.where(sp, "spread", "total")
    d["selection"] = np.select([sp & d.side.eq("A"), sp & d.side.eq("B"), ~sp & d.side.eq("A")],
                               ["home", "away", "over"], default="under")
    d.loc[sp & d.side.eq("B"), "line"] = d.loc[sp & d.side.eq("B"), "line"] * (1 if sign_b == 1 else -1)
    tot_b = ~sp & d.side.ne("A")
    if TOTAL_B_RULE == "negate":
        d.loc[tot_b, "line"] = -d.loc[tot_b, "line"]
    elif TOTAL_B_RULE == "ffill_from_A":
        # side B carries no usable line: take the latest side-A line at or before its timestamp
        d = d.sort_values("ts", kind="stable")
        for (mk, bk), g in d[~sp].groupby(["matchKey", "book"]):
            a_line = g[g.side == "A"].set_index("ts")["line"]
            if a_line.empty:
                continue
            ix = g[g.side != "A"].index
            pos = np.searchsorted(a_line.index.to_numpy(), g.loc[ix, "ts"].to_numpy(), side="right") - 1
            d.loc[ix, "line"] = np.where(pos >= 0, a_line.to_numpy()[np.clip(pos, 0, None)], np.nan)
        d = d[d["line"].notna()]
    d["created_at_utc"] = pd.to_datetime(d["ts"], unit="ms", utc=True)
    d["active"] = d["eff"].notna() & ~d["del"].fillna(False).astype(bool)
    d["price"] = d["eff"].where(d["active"], 2.0).astype(float)
    d["limit"] = d["mx"].astype(float)
    cols = ["game_id", "book", "market", "created_at_utc", "price", "limit", "active", "selection", "line"]
    return d[d.price > 1.0][cols].sort_values("created_at_utc", kind="stable").reset_index(drop=True)


def map_games(ss: pd.DataFrame, games: pd.DataFrame) -> tuple[dict, dict]:
    m = ss.drop_duplicates("matchKey")[["matchKey", "start_ms", "home", "away"]].copy()
    m["ko"] = pd.to_datetime(m.start_ms, unit="ms", utc=True)
    m["h"], m["a"] = m.home.map(abbr), m.away.map(abbr)
    g = games[games.season == 2026].copy()
    gmap, info = {}, {"matchkeys": len(m), "name_unmapped": int(m.h.isna().sum() + m.a.isna().sum())}
    for r in m.itertuples():
        c = g[(g.home_team == r.h) & (g.away_team == r.a) & ((g.kickoff_utc - r.ko).abs() <= pd.Timedelta(minutes=15))]
        if len(c) == 1:
            gmap[r.matchKey] = c.game_id.iloc[0]
    info["mapped"] = len(gmap)
    return gmap, info


def compare_closes(tp: pd.DataFrame, ts: pd.DataFrame, games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ko = games.set_index("game_id")["kickoff_utc"]
    rows = []
    for gid in sorted(set(tp.game_id) & set(ts[ts.book == "pinnacle"].game_id)):
        a = tp[tp.game_id == gid]
        s = ts[(ts.game_id == gid) & (ts.book == "pinnacle")]
        for market in ("spread", "total"):
            ca, cs = close_at(a, market, ko[gid]), close_at(s, market, ko[gid])
            r = {"game_id": gid, "market": market, "op_missing": ca.missing_reason, "ss_missing": cs.missing_reason}
            if ca.board and cs.board:
                r.update(op_line=ca.board.line, ss_line=cs.board.line, same_line=bool(ca.board.line == cs.board.line),
                         line_diff=abs(ca.board.line - cs.board.line),
                         gap_pp=100 * abs(ca.board.fair_a - cs.board.fair_a) if ca.board.line == cs.board.line else np.nan)
                if ca.board.line != cs.board.line:
                    ba, bs = board_at(a, market, ca.cutoff_utc), board_at(s, market, cs.cutoff_utc)
                    r["op_line_offered_in_ss"] = bool((bs["line"] == ca.board.line).any()) if len(bs) else False
                    r["ss_line_offered_in_op"] = bool((ba["line"] == cs.board.line).any()) if len(ba) else False
                    r["balance_gap_op_pp"] = 100 * abs(ca.board.fair_a - 0.5)
                    r["balance_gap_ss_pp"] = 100 * abs(cs.board.fair_a - 0.5)
            rows.append(r)
    d = pd.DataFrame(rows)
    out = {}
    for market in ("spread", "total"):
        x = d[d.market == market]
        both = x.dropna(subset=["op_line"]).copy()
        both["same_line"] = both["same_line"].astype(bool)
        gap = both.gap_pp.dropna()
        out[market] = {"shared_games": int(len(x)), "both_have_close": int(len(both)),
                       "same_line_pct": round(float(100 * both.same_line.mean()), 1) if len(both) else None,
                       "median_gap_pp": round(float(gap.median()), 3) if len(gap) else None,
                       "p95_gap_pp": round(float(gap.quantile(0.95)), 3) if len(gap) else None,
                       "median_line_diff_when_different": round(float(both[~both.same_line].line_diff.median()), 2)
                       if (~both.same_line).any() else None,
                       "when_lines_differ": ({
                           "games": int((~both.same_line).sum()),
                           "oddspapi_line_also_offered_by_smartstake": int(both.get("op_line_offered_in_ss", pd.Series(dtype=bool)).fillna(False).sum()),
                           "smartstake_line_also_offered_by_oddspapi": int(both.get("ss_line_offered_in_op", pd.Series(dtype=bool)).fillna(False).sum()),
                           "median_oddspapi_distance_from_even_pp": round(float(both["balance_gap_op_pp"].median()), 2),
                           "median_smartstake_distance_from_even_pp": round(float(both["balance_gap_ss_pp"].median()), 2)}
                           if (~both.same_line).any() else None),
                       "op_missing_close": int(x.op_missing.notna().sum()), "ss_missing_close": int(x.ss_missing.notna().sum())}
        out[market]["pass"] = bool(len(both) >= 30 and out[market]["same_line_pct"] >= 100 * PASS_LINE
                                   and out[market]["median_gap_pp"] is not None
                                   and out[market]["median_gap_pp"] < PASS_GAP_PP)
    return d, out


def clv_both(games: pd.DataFrame, tp: pd.DataFrame, ts: pd.DataFrame, flag: bool) -> dict:
    """ridge_v2_open bet rows from the OddsPapi ticks (frozen rule), line CLV vs each feed's Pinnacle close."""
    model = ridge_v2_open_predictions(games)
    played = games[games.season == 2026].dropna(subset=["home_score"]).set_index("game_id")
    pin = ts[ts.book == "pinnacle"]
    res = []
    for gid in sorted(set(tp.game_id) & set(pin.game_id)):
        if gid not in played.index or gid not in model.index:
            continue
        ko = played.loc[gid, "kickoff_utc"]
        for row in game_rows(tp[tp.game_id == gid], ko, {"ridge_v2_open": model.loc[gid]}):
            if not row.get("bet"):
                continue
            market, sel = row["market"], row["selection"]
            cs = close_at(pin[pin.game_id == gid], market, ko)
            if cs.board is None:
                continue
            if market == "spread":
                bet_line = row["bet_line"] if sel == "home" else -row["bet_line"]
                lclv = line_clv(sel, bet_line, cs.board.line if sel == "home" else -cs.board.line, market="spread")
            else:
                lclv = line_clv(sel, row["bet_line"], cs.board.line, market="total")
            res.append({"market": market, "clv_op": row["line_clv"], "clv_ss": lclv})
    d = pd.DataFrame(res)
    if d.empty:
        return {"bets": 0}
    out = {"bets": int(len(d))}
    for market, x in d.groupby("market"):
        out[market] = {"bets": int(len(x)), "mean_clv_oddspapi": round(float(x.clv_op.mean()), 3),
                       "mean_clv_smartstake": round(float(x.clv_ss.mean()), 3),
                       "mean_diff": round(float((x.clv_ss - x.clv_op).mean()), 3),
                       "identical_pct": round(float(100 * np.isclose(x.clv_op, x.clv_ss).mean()), 1)}
    return out


def lead_lag(ts: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Descriptive: after a Pinnacle main-line move of >= 1.5 pp (5-minute grid, last 6 hours), the share of other books
    whose main-line fair probability (same line) moved the same way by at least half as much within 5 and 30 minutes."""
    ko = games.set_index("game_id")["kickoff_utc"]
    grid_n = GRID_HOURS * 60 // GRID_MIN
    stats = {b: {"moves": 0, "follow5": 0, "follow30": 0} for b in BOOKS if b != "pinnacle"}
    pin_revert, pin_moves = 0, 0
    for gid in sorted(ts.game_id.unique()):
        for market in ("spread", "total"):
            sub = {b: ts[(ts.game_id == gid) & (ts.book == b) & (ts.market == market)] for b in BOOKS}
            if sub["pinnacle"].empty:
                continue
            times = [ko[gid] - pd.Timedelta(minutes=15) - pd.Timedelta(minutes=GRID_MIN * i) for i in range(grid_n, -1, -1)]
            fair = {}
            for b in BOOKS:
                if sub[b].empty:
                    continue
                s = []
                for t in times:
                    bd = main_line_at(sub[b], market, t)
                    s.append((bd.line, bd.fair_a) if bd else (np.nan, np.nan))
                fair[b] = np.array(s)
            p = fair["pinnacle"]
            for i in range(1, len(times) - 6):
                if not (np.isfinite(p[i - 1, 1]) and np.isfinite(p[i, 1])) or p[i, 0] != p[i - 1, 0]:
                    continue
                move = 100 * (p[i, 1] - p[i - 1, 1])
                if abs(move) < MOVE_PP:
                    continue
                pin_moves += 1
                after = 100 * (p[i + 6, 1] - p[i - 1, 1]) if p[i + 6, 0] == p[i, 0] else np.nan
                pin_revert += bool(np.isfinite(after) and abs(after) < abs(move) / 2)
                for b in stats:
                    if b not in fair:
                        continue
                    f = fair[b]
                    if not (np.isfinite(f[i - 1, 1]) and f[i - 1, 0] == p[i, 0]):
                        continue
                    stats[b]["moves"] += 1
                    for k, key in ((1, "follow5"), (6, "follow30")):
                        if f[i + k, 0] == f[i - 1, 0] and np.isfinite(f[i + k, 1]):
                            d = 100 * (f[i + k, 1] - f[i - 1, 1])
                            stats[b][key] += bool(np.sign(d) == np.sign(move) and abs(d) >= abs(move) / 2)
    out = {"pinnacle_moves": pin_moves, "pinnacle_reverted_within_30min": pin_revert}
    for b, s in stats.items():
        out[b] = {**s, "follow5_pct": round(100 * s["follow5"] / s["moves"], 1) if s["moves"] else None,
                  "follow30_pct": round(100 * s["follow30"] / s["moves"], 1) if s["moves"] else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--smartstake", required=True)
    ap.add_argument("--out", default="docs/results/experiments/smartstake_check.md")
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip-lead-lag", action="store_true")
    a = ap.parse_args(argv)

    raw = load_ticks(a.ticks)
    raw = raw[~is_holdout(raw["game_id"])]
    assert (raw["season"] == 2026).all()
    games = load_games()
    flag, oinfo = orientation(raw, load_nflverse_lines())
    if not oinfo["passes"]:
        raise SystemExit(f"OddsPapi orientation check failed: {oinfo}")
    tp = pd.concat([orient(r, handicap_is_p1=flag).assign(game_id=gid) for gid, r in raw.groupby("game_id")],
                   ignore_index=True)

    ss = load_smartstake(Path(a.smartstake))
    sign_b = b_line_sign(ss)
    global TOTAL_B_RULE
    diag = total_diag(ss)
    print("total diag", json.dumps(diag), flush=True)
    if diag["shared_line_values"] == 0:
        TOTAL_B_RULE = "negate" if diag["shared_line_values_if_B_negated"] > 0 else "ffill_from_A"
    gmap, minfo = map_games(ss, games)
    ts = to_ticks(ss, gmap, sign_b)
    print("mapping", minfo, "b_line_sign", sign_b, flush=True)

    detail, closes = compare_closes(tp, ts, games)
    summary = {"mapping": minfo, "side_b_line_sign": sign_b, "total_b_rule": TOTAL_B_RULE, "total_encoding": diag,
               "closes": closes}
    summary["clv"] = clv_both(games, tp, ts, flag)
    if not a.skip_lead_lag:
        summary["lead_lag"] = lead_lag(ts, games)

    L = ["# SmartStake cross-check of the OddsPapi Pinnacle close", "",
         "Experiment `20261202-smartstake-01`, pre-registered in "
         "[preregistration_hf_review.md](../../methodology/preregistration_hf_review.md) (section C). Generated "
         f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `scripts/experiments/smartstake_check.py` in GitHub "
         "Actions. Aggregates only: no single game's line, price or limit is published (vendor terms).", "",
         f"Game mapping: {json.dumps(minfo)}; side-B spread line convention sign {sign_b:+d}; total side-B rule `{TOTAL_B_RULE}`. "
         f"Pinnacle total encoding (aggregates): {json.dumps(diag)}", "",
         "## Step 1: Pinnacle close agreement (kickoff - 15 min, locked main-line rule)", "",
         "| market | shared games | both have a close | same line % | median gap pp | p95 gap pp | pass (>=95% same line, median gap < 0.5 pp) |",
         "|---|---|---|---|---|---|---|"]
    for m, c in closes.items():
        L.append(f"| {m} | {c['shared_games']} | {c['both_have_close']} | {c['same_line_pct']} | {c['median_gap_pp']} | "
                 f"{c['p95_gap_pp']} | **{'pass' if c['pass'] else 'fail'}** |")
    L += ["", f"When the two main lines differ: {json.dumps({m: c['when_lines_differ'] for m, c in closes.items()})}. Closes missing: {json.dumps({m: {'oddspapi': c['op_missing_close'], 'smartstake': c['ss_missing_close']} for m, c in closes.items()})}. "
          f"Median line difference when lines differ: {json.dumps({m: c['median_line_diff_when_different'] for m, c in closes.items()})}.", "",
          "## Step 2: ridge_v2_open line CLV against each feed's close", "", "```", json.dumps(summary["clv"], indent=1), "```", ""]
    if "lead_lag" in summary:
        L += ["## Step 3 (descriptive): do other books follow Pinnacle moves?", "",
              f"Pinnacle main-line moves of at least {MOVE_PP} pp (no-vig) on a {GRID_MIN}-minute grid over the last "
              f"{GRID_HOURS} hours before the close; 'follow' = the book's same-line fair probability moved the same way by "
              "at least half as much.", "", "```", json.dumps(summary["lead_lag"], indent=1), "```", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({m: c["pass"] for m, c in closes.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
