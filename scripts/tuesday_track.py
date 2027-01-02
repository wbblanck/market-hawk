"""Paper-track the deeper-trees XGBoost (``xgb_v3_deep``) on the lines available Tuesday at noon ET.

Will, 2027-01-02: "let's paper track the Tuesday number from now on". On weeks 1-16 of 2026 its Tuesday picks went
124-104 on over/unders and 113-107 on spreads against Pinnacle's Tuesday-noon lines
(docs/results/experiments/open_tuesday_2026_preds.csv); this tests that on games nobody had seen. Paper only.

    python scripts/tuesday_track.py save --weather-dir /tmp/weather     # Tuesday, 12:00 to 6:00 PM ET, once a week
    python scripts/tuesday_track.py report                              # record so far

``save`` writes ``tuesday_<date>.json``: for every game in the next 7 days, the model's margin and total, and the
DraftKings spread, total and prices on the board at that moment. A saved week is never overwritten. The rule is the same as the
Model race: 1 unit on the model's side of that line, every game, no minimum edge, pushes refunded.

Same setup as the 2026 test: results count 8 hours after kickoff (so Monday night's game is in), current-season injury
rows without a timestamp are hidden, weather is the forecast on hand that day, 2025 is never loaded. Two differences:
the line is DraftKings, not Pinnacle (whose live feed we do not have), and the forecast is Open-Meteo's default model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import numpy as np
import pandas as pd

import shadow_results as sr
from nfl_market.markets.bet_log import settle

MODEL = "xgb_v3_deep"
ET = "America/New_York"
TUESDAY_DIR = "/mnt/project-files/market-hawk/picks/tuesday"
KNOWN_AFTER = pd.Timedelta(hours=8)
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?limit=100&week={week}&seasontype={kind}"
PLAYOFF_WEEK = {"WC": 1, "DIV": 2, "CON": 3, "SB": 5}  # ESPN's numbering; 4 is the Pro Bowl


# ----------------------------------------------------------------------------- saving
def tuesday_noon(kickoff: pd.Timestamp) -> pd.Timestamp:
    """The last Tuesday 12:00 ET before kickoff."""
    local = kickoff.tz_convert(ET).tz_localize(None)
    t = local.normalize() - pd.Timedelta(days=(local.weekday() - 1) % 7) + pd.Timedelta(hours=12)
    if t >= local:
        t -= pd.Timedelta(days=7)
    return t.tz_localize(ET).tz_convert("UTC")


def in_window(now: pd.Timestamp) -> bool:
    t = now.tz_convert(ET)
    return t.weekday() == 1 and 12 <= t.hour < 18


def hide_untimed_injuries(season: int) -> None:
    """Injury rows of the live season carry no timestamp and would count as known at any time; date them out of reach."""
    from nfl_market.features import external

    panels = dict(external.default_panels())
    inj = panels["injuries"].copy()
    dm = pd.to_datetime(inj["date_modified"], utc=True, errors="coerce")
    bad = dm.isna() & inj["season"].astype(int).ge(season)
    inj["date_modified"] = dm.mask(bad, pd.Timestamp("2100-01-01", tz="UTC"))
    panels["injuries"] = inj
    external.set_panels(panels)


def predict(games: pd.DataFrame, upcoming: pd.DataFrame, as_of: pd.Timestamp, forecasts: pd.DataFrame) -> pd.DataFrame:
    """The model's margin and total for ``upcoming``, trained on every game finished 8 hours or more before ``as_of``."""
    from shadow_track import build, fit_predict

    g = games.copy()
    g["label_available_at_utc"] = (g["kickoff_utc"] + KNOWN_AFTER).where(g["home_score"].notna())
    g["prediction_time_utc"] = g["kickoff_utc"].map(tuesday_noon)
    return fit_predict(build(MODEL), g, as_of, g[g["game_id"].isin(upcoming["game_id"])], forecasts)


def missing_results(games: pd.DataFrame, epa_ids: set[str], as_of: pd.Timestamp) -> list[str]:
    """Games from the last 8 days that should be in by now but have no final score or no play-by-play summary."""
    g = games[(games["kickoff_utc"] + KNOWN_AFTER < as_of) & (games["kickoff_utc"] > as_of - pd.Timedelta(days=8))]
    return sorted(g.loc[g["home_score"].isna() | ~g["game_id"].isin(epa_ids), "game_id"])


def fetch_espn(upcoming: pd.DataFrame, out: Path) -> None:
    """ESPN's scoreboard (DraftKings lines) for each week in ``upcoming``, merged into one file."""
    events = []
    for kind, week in sorted({(t, int(w)) for t, w in zip(upcoming["game_type"], upcoming["week"])}):
        url = ESPN.format(week=week if kind == "REG" else PLAYOFF_WEEK[kind], kind=2 if kind == "REG" else 3)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https host)
            events += json.loads(r.read())["events"]
    out.write_text(json.dumps({"events": events}))


def read_lines(espn_json: Path) -> dict[str, dict]:
    """game_id -> DraftKings home spread, total and the price of each side, through the picks page's own loader."""
    import duckdb

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "q.duckdb"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "load_espn_odds.py"), str(espn_json), str(db)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"load_espn_odds.py failed: {r.stderr[-500:]}")
        print(r.stdout.strip())
        with duckdb.connect(str(db), read_only=True) as con:
            q = con.execute("select event_id, market, selection, line, odds_american from quote_snapshots "
                            "where market in ('spread', 'total')").fetchall()
    out: dict[str, dict] = {}
    for gid, market, sel, line, odds in q:
        g = out.setdefault(gid, dict(mkt_home_spread=None, mkt_total=None, cand=[]))
        g["cand"].append(dict(market=market, sel=sel, line=float(line), odds=int(odds)))
        if market == "spread" and sel == "home":
            g["mkt_home_spread"] = float(line)
        if market == "total" and sel == "over":
            g["mkt_total"] = float(line)
    return out


def save(a) -> int:
    from nfl_market.data.games import download_games, load_games
    from nfl_market.data.nflverse_ext import EXT_DIR, TEAM_PANEL, download
    from nfl_market.holdout import exclude_holdout
    from price_slate import stadium_forecasts

    now = pd.Timestamp.now(tz="UTC")
    if not (a.test or in_window(now)):
        print("not saved: this only runs on a Tuesday from 12:00 to 6:00 PM ET (--test writes a file that is never counted)")
        return 2
    day = now.tz_convert(ET).strftime("%Y-%m-%d")
    out = Path(a.out_dir) / f"{'test' if a.test else 'tuesday'}_{day}.json"
    if out.exists() and not a.test:
        print(f"not saved: {out} already exists, and a saved week is never changed")
        return 2
    if not a.no_refresh:
        download_games(refresh=True)
    games = exclude_holdout(load_games())
    upcoming = games[(games["kickoff_utc"] > now) & (games["kickoff_utc"] <= now + pd.Timedelta(days=7)) & games["home_score"].isna()]
    if upcoming.empty:
        print("no games in the next 7 days, nothing to save")
        return 0
    season = int(upcoming["season"].max())
    if not a.no_refresh:
        download(season, refresh_seasons=(season,))
    gone = missing_results(games, set(pd.read_parquet(EXT_DIR / TEAM_PANEL)["game_id"]), now)
    if gone and not a.allow_missing:
        print(f"not saved: last week's results are not all in yet: {gone}. Run again later, or pass --allow-missing.")
        return 3
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(a.espn) if a.espn else Path(tmp) / "espn.json"
        if not a.espn:
            fetch_espn(upcoming, src)
        lines = read_lines(src)
    captured = pd.Timestamp.now(tz="UTC")
    upcoming = upcoming[upcoming["kickoff_utc"] > captured]
    if not set(upcoming["game_id"]) & set(lines) and not a.test:
        print("not saved: no DraftKings line for any game")
        return 3
    fc = stadium_forecasts(upcoming, ":memory:", a.weather_dir)
    hide_untimed_injuries(season)
    p = predict(games, upcoming, now, fc).set_index("game_id")
    wx = fc.set_index("game_id")
    num = lambda v, n: None if v is None or not np.isfinite(v) else round(float(v), n)  # noqa: E731
    rows = [dict(id=r.game_id, kick=r.kickoff_utc.isoformat(), away=r.away_team, home=r.home_team, week=int(r.week), game_type=r.game_type,
                 **lines.get(r.game_id, dict(mkt_home_spread=None, mkt_total=None, cand=[])),
                 preds={MODEL: dict(margin=num(p.at[r.game_id, "pred_margin"], 3), total=num(p.at[r.game_id, "pred_total"], 3))},
                 weather=dict(outdoor=bool(wx.at[r.game_id, "outdoor"]), unknown=bool(wx.at[r.game_id, "weather_unknown"]),
                              wind_mph=num(wx.at[r.game_id, "fc_wind_mph"], 1), temp_f=num(wx.at[r.game_id, "fc_temp_f"], 1),
                              precip_mm=num(wx.at[r.game_id, "fc_precip_mm"], 2)))
            for r in upcoming.sort_values("kickoff_utc").itertuples(index=False)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(saved_at=captured.isoformat(), model=MODEL, book="draftkings", missing_results=gone, games=rows), indent=1))
    for r in rows:
        t, s = sr.pick(r, MODEL, "total"), sr.pick(r, MODEL, "spread")
        print(f"{r['away']} @ {r['home']}: {sr._pick_txt(r, t, 'total')}, {sr._pick_txt(r, s, 'spread')}"
              f"{'  (no weather forecast)' if r['weather']['unknown'] else ''}")
    print(f"wrote {out}: {len(rows)} games, {sum(r['mkt_total'] is not None for r in rows)} with a line")
    return 0


# ----------------------------------------------------------------------------- grading
def load_rows(tuesday_dir: str | Path, scores: pd.DataFrame) -> list[dict]:
    """One row per tracked game from the saved Tuesdays, in the shape ``shadow_results`` grades; the first save of a game counts."""
    sc = scores.set_index("game_id")
    rows: dict[str, dict] = {}
    for f in sorted(Path(tuesday_dir).glob("tuesday_*.json")):
        for g in json.loads(f.read_text())["games"]:
            if g["id"] in rows:
                continue
            r = dict(g, final=False)
            if g["id"] in sc.index and pd.notna(sc.at[g["id"], "home_score"]) and pd.notna(sc.at[g["id"], "away_score"]):
                hs, as_ = float(sc.at[g["id"], "home_score"]), float(sc.at[g["id"], "away_score"])
                r.update(final=True, home_score=hs, away_score=as_, margin=hs - as_, total=hs + as_,
                         close_total=sc.at[g["id"], "total_line"], close_home_spread=-sc.at[g["id"], "spread_line"])
            rows[g["id"]] = r
    return sorted(rows.values(), key=lambda r: r["kick"])


def close_record(rows: list[dict], kind: str) -> tuple[int, int, int]:
    """W-L-P of the same Tuesday sides, settled on the nflverse closing line."""
    n = dict(win=0, loss=0, push=0)
    for r in rows:
        b = sr.pick(r, MODEL, kind)
        if not r["final"] or b is None:
            continue
        line = r["close_total"] if kind == "total" else r["close_home_spread"] * (1 if b["sel"] == "home" else -1)
        if pd.notna(line):
            n[settle(b["market"], b["sel"], float(line), r["margin"], r["total"])] += 1
    return n["win"], n["loss"], n["push"]


def section(tuesday_dir: str | Path, scores: pd.DataFrame) -> str:
    """The tracker's part of the Model race tab; "" until the first Tuesday is saved."""
    rows = load_rows(tuesday_dir, scores)
    if not rows:
        return ""
    panels = []
    for kind, title, was in (("total", "Over/under", "124-104"), ("spread", "Point spread", "113-107")):
        w, l, p = close_record(rows, kind)
        panels.append(sr._panel(rows, MODEL, kind, f"{title}: Tuesday number",
                                f"Same picks on the closing line: {w}-{l}-{p}. Weeks 1-16 of 2026, tested after the fact on Pinnacle's Tuesday lines: {was}."))
    body = []
    for r in [r for r in rows if not r["final"]] + [r for r in reversed(rows) if r["final"]]:
        cells = []
        for kind in ("total", "spread"):
            b = sr.graded(r, MODEL, kind)
            txt = f'{sr._pick_txt(r, b, kind)} {sr._odds(b["odds"])}' if b else "no pick"
            if b and r["final"]:
                txt += {"win": ' <span class="won">Won</span>', "loss": ' <span class="lost">Lost</span>', "push": " Push"}[b["result"]]
            cells.append(f"<td>{txt}</td>")
        fin = f'{r["away_score"]:.0f}-{r["home_score"]:.0f}' if r["final"] else ""
        ko = pd.Timestamp(r["kick"]).tz_convert(ET).strftime("%a %b %-d, %-I:%M %p")
        body.append(f'<tr><td>{r["away"]} @ {r["home"]}<br><span class="fine">{ko}</span></td>{"".join(cells)}<td class="num">{fin}</td></tr>')
    return ('<h3 style="font-family:var(--display);margin:6px 0 0">Tuesday number (deeper-trees XGBoost)</h3>'
            '<p class="fine">Picks and DraftKings lines are saved Tuesday around noon ET and never changed. 1 unit on the model\'s side of every game, '
            'no minimum edge, pushes refunded. Started Jan 5, 2027. Paper only, and not part of the record on the Picks tab.</p>'
            f'<div class="two">{"".join(panels)}</div>'
            '<div class="scroll"><table><thead><tr><th>Game</th><th>Over/under</th><th>Spread</th><th class="num">Final</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def report(a) -> int:
    from nfl_market.data.games import download_games

    rows = load_rows(a.out_dir, pd.read_csv(download_games(refresh=not a.no_refresh)))
    print(f"{len(rows)} tracked games, {sum(r['final'] for r in rows)} final")
    for kind in ("total", "spread"):
        x = sr.record(rows, MODEL, kind)
        w, l, p = close_record(rows, kind)
        print(f"{kind}: {x['w']}-{x['l']}-{x['p']} {x['units']:+.2f}u on Tuesday's line; same picks on the closing line {w}-{l}-{p}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("save", "report"))
    ap.add_argument("--out-dir", default=TUESDAY_DIR)
    ap.add_argument("--weather-dir", default=None, help="saved Open-Meteo forecasts, <stadium_id>.json; default: fetch them")
    ap.add_argument("--espn", default=None, help="saved ESPN scoreboard JSON; default: fetch it")
    ap.add_argument("--no-refresh", action="store_true", help="use the nflverse files already on disk")
    ap.add_argument("--allow-missing", action="store_true", help="save even though some of last week's results are not in")
    ap.add_argument("--test", action="store_true", help="any day; writes test_<date>.json, which is never counted")
    a = ap.parse_args(argv)
    return save(a) if a.cmd == "save" else report(a)


if __name__ == "__main__":
    raise SystemExit(main())
