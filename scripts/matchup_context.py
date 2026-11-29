"""Matchup context for the picks page: season-to-date team stats from nflverse play-by-play, ranked 1-32.

This is DESCRIPTIVE context. The model does not use these numbers (except the EPA it already has in its own
features), and the page says so. A stat moves out of this block only when a backtest shows it helps the model.

Data: nflverse play_by_play_<season>.parquet (CC-BY 4.0), the live season only, using games played before the
game being described (``game_date < kickoff date``). No holdout season is ever loaded.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

SEASON_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
COLS = ["game_id", "game_date", "posteam", "defteam", "pass", "rush", "epa", "success", "qb_dropback", "yards_gained",
        "pass_attempt", "rush_attempt", "down", "third_down_converted", "third_down_failed", "special",
        "fixed_drive", "fixed_drive_result", "passer_player_id", "passer_player_name", "sack"]
ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}

# (key, label, formatter, higher_is_better_for_offence)
METRICS = [
    ("epa_play", "EPA / play", "{:+.2f}"),
    ("success", "Success rate", "{:.1%}"),
    ("epa_db", "EPA / dropback", "{:+.2f}"),
    ("epa_rush", "EPA / rush", "{:+.2f}"),
    ("explosive", "Explosive play rate", "{:.1%}"),
    ("ypp", "Yards / pass attempt", "{:.2f}"),
    ("ypr", "Yards / rush", "{:.2f}"),
    ("third", "Third-down rate", "{:.1%}"),
    ("ppd", "Points / drive (TD, FG)", "{:.2f}"),
]


def load_pbp(season: int, cache_dir: str | Path = "/tmp/mh_pbp") -> pd.DataFrame | None:
    """Download (once) and read the live-season play-by-play. Returns None when it cannot be had, so the page still builds."""
    try:
        import httpx

        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"pbp_{season}.parquet"
        if not path.exists() or pd.Timestamp.now().timestamp() - path.stat().st_mtime > 6 * 3600:
            with httpx.stream("GET", SEASON_URL.format(season=season), follow_redirects=True, timeout=300) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        df = pd.read_parquet(path, columns=COLS)
        df["game_date"] = pd.to_datetime(df["game_date"])
        return df
    except Exception as exc:  # network, schema or disk trouble must never stop the page being built
        print(f"matchup context unavailable: {exc}")
        return None


def _side(p: pd.DataFrame, team_col: str) -> pd.DataFrame:
    """Per-team stats for one side of the ball (team_col is posteam for offence, defteam for defence)."""
    plays = p[(p["pass"] == 1) | (p["rush"] == 1)]
    plays = plays[plays["epa"].notna()]
    g = plays.groupby(team_col)
    out = pd.DataFrame({"epa_play": g["epa"].mean(), "success": g["success"].mean()})
    db = plays[plays["qb_dropback"] == 1].groupby(team_col)["epa"].mean()
    rush = plays[plays["rush"] == 1].groupby(team_col)["epa"].mean()
    out["epa_db"], out["epa_rush"] = db, rush
    exp = ((plays["pass"] == 1) & (plays["yards_gained"] >= 20)) | ((plays["rush"] == 1) & (plays["yards_gained"] >= 10))
    out["explosive"] = exp.groupby(plays[team_col]).mean()
    out["ypp"] = p[p["pass_attempt"] == 1].groupby(team_col)["yards_gained"].mean()
    out["ypr"] = p[p["rush_attempt"] == 1].groupby(team_col)["yards_gained"].mean()
    t = p[(p["down"] == 3) & ((p["third_down_converted"] == 1) | (p["third_down_failed"] == 1))]
    out["third"] = t.groupby(team_col)["third_down_converted"].mean()
    # points per drive: touchdown 7, field goal 3, from the offence's view (opponent score on a turnover is not counted)
    d = p.dropna(subset=["fixed_drive", "posteam"]).groupby(["game_id", "fixed_drive", "posteam", "defteam"])["fixed_drive_result"].last().reset_index()
    d["pts"] = d["fixed_drive_result"].map({"Touchdown": 7.0, "Field goal": 3.0}).fillna(0.0)
    out["ppd"] = d.groupby(team_col)["pts"].mean()
    return out


def tables(pbp: pd.DataFrame, before: pd.Timestamp) -> dict:
    """Stats for every team using games played before `before` (a date)."""
    p = pbp[pbp["game_date"] < pd.Timestamp(before).tz_localize(None).normalize()]
    off, dfn = _side(p, "posteam"), _side(p, "defteam")
    # special teams: EPA on kicks and punts, for the kicking and the returning team
    s = p[(p["special"] == 1) & p["epa"].notna() & p["posteam"].notna()]
    st = s.groupby("posteam")["epa"].sum().add((-s.groupby("defteam")["epa"].sum()), fill_value=0.0)
    # quarterbacks: season dropback EPA, and who played most in each team's latest game
    db = p[(p["qb_dropback"] == 1) & p["epa"].notna() & p["passer_player_id"].notna()]
    q = db.groupby(["posteam", "passer_player_id", "passer_player_name"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index()
    qualified = q[q.n >= 100].copy()
    qualified["rank"] = qualified["epa"].rank(ascending=False, method="min").astype(int)
    latest = db[db["game_date"] == db.groupby("posteam")["game_date"].transform("max")]
    starter = latest.groupby("posteam")["passer_player_id"].agg(lambda s: s.value_counts().index[0])
    return dict(off=off, dfn=dfn, st=st, q=q, qualified=qualified, starter=starter, games=int(p["game_id"].nunique()))


def _rank(series: pd.Series, team: str, higher_better: bool) -> int | None:
    if team not in series.index or pd.isna(series[team]):
        return None
    return int(series.rank(ascending=not higher_better, method="min")[team])


def _chip(rank: int | None) -> str:
    if rank is None:
        return '<i class="rk">&ndash;</i>'
    cls = "g" if rank <= 8 else "r" if rank >= 25 else "y"
    suf = "th" if 10 <= rank % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th")
    return f'<i class="rk {cls}">{rank}{suf}</i>'


def _block(t: dict, atk: str, dfn: str) -> str:
    rows = []
    for key, label, fmt in METRICS:
        ov, dv = t["off"][key].get(atk), t["dfn"][key].get(dfn)
        if ov is None or dv is None or pd.isna(ov) or pd.isna(dv):
            continue
        # defence: a lower number is better, except nothing here where higher is better for the defence
        rows.append(f'<div class="cr"><b>{fmt.format(ov)}</b>{_chip(_rank(t["off"][key], atk, True))}'
                    f'<span>{label}</span>{_chip(_rank(t["dfn"][key], dfn, False))}<b>{fmt.format(dv)}</b></div>')
    if not rows:
        return ""
    return f'<div class="cx"><div class="chd"><b>{html.escape(atk)} offence</b><b>{html.escape(dfn)} defence</b></div>{"".join(rows)}</div>'


def _qb(t: dict, team: str) -> str:
    pid = t["starter"].get(team)
    if pid is None:
        return ""
    q = t["q"][t["q"].passer_player_id == pid]
    if q.empty:
        return ""
    r = q.iloc[0]
    rk = t["qualified"][t["qualified"].passer_player_id == pid]
    chip = _chip(int(rk["rank"].iloc[0])) if len(rk) else '<i class="rk">&lt;100 dropbacks</i>'
    return f'{html.escape(team)}: <b>{html.escape(str(r.passer_player_name))}</b> {r.epa:+.2f} EPA per dropback {chip}'


def context_html(t: dict | None, away: str, home: str) -> str:
    """The 'Matchup context' block for one game, or '' when no data."""
    if not t or not t["games"]:
        return ""
    away, home = ALIASES.get(away, away), ALIASES.get(home, home)
    a_block, h_block = _block(t, away, home), _block(t, home, away)
    if not a_block and not h_block:
        return ""
    st = t["st"]
    st_txt = ""
    if away in st.index and home in st.index:
        st_txt = (f'<p class="cst">Special teams EPA, season to date: {html.escape(away)} <b>{st[away]:+.1f}</b> {_chip(_rank(st, away, True))} · '
                  f'{html.escape(home)} <b>{st[home]:+.1f}</b> {_chip(_rank(st, home, True))}</p>')
    qbs = "".join(f"<p class=\"cst\">{x}</p>" for x in (_qb(t, away), _qb(t, home)) if x)
    return ('<h4>Matchup context <span class="nm">not used by the model</span></h4>'
            '<p class="fine">Season-to-date numbers from nflverse play-by-play, ranked among 32 teams (1st is best, so a low defensive number is a good rank). '
            'These show how the matchup looks on paper. They are not the reasons for the pick unless they appear in the bars above.</p>'
            + a_block + h_block + qbs + st_txt)


class Context:
    """Lazy per-date cache so each game is described with only the games played before it."""

    def __init__(self, pbp: pd.DataFrame | None):
        self.pbp, self._cache = pbp, {}

    def for_game(self, away: str, home: str, kick: pd.Timestamp) -> str:
        if self.pbp is None:
            return ""
        day = pd.Timestamp(kick).tz_convert("America/New_York").normalize().tz_localize(None)
        if day not in self._cache:
            self._cache[day] = tables(self.pbp, day)
        return context_html(self._cache[day], away, home)

    def summary(self, away: str, home: str, kick: pd.Timestamp) -> str:
        """One plain sentence for 'What the model missed': the biggest on-paper edge going in."""
        if self.pbp is None:
            return ""
        day = pd.Timestamp(kick).tz_convert("America/New_York").normalize().tz_localize(None)
        if day not in self._cache:
            self._cache[day] = tables(self.pbp, day)
        t = self._cache[day]
        away, home = ALIASES.get(away, away), ALIASES.get(home, home)
        notes = []
        for atk, dfn in ((away, home), (home, away)):
            for key, label, _ in METRICS[:3]:
                ra, rd = _rank(t["off"][key], atk, True), _rank(t["dfn"][key], dfn, False)
                if ra and rd and ra <= 8 and rd >= 25:
                    notes.append((rd - ra, f"{atk}'s offence ranked {ra} in {label.lower()} going in and {dfn}'s defence ranked {rd}"))
                if ra and rd and ra >= 25 and rd <= 8:
                    notes.append((ra - rd, f"{atk}'s offence ranked {ra} in {label.lower()} going in against {dfn}'s defence at {rd}"))
        if not notes:
            return ""
        return max(notes)[1][0].upper() + max(notes)[1][1:] + ". This is context, not something the model used."


CTX_CSS = """
:root{--bad:#b3261e}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bad:#ff8a80}}
:root[data-theme="dark"]{--bad:#ff8a80}
h4 .nm{font-family:var(--mono);font-size:.62rem;letter-spacing:.06em;text-transform:uppercase;font-weight:500;color:var(--muted);border:1px solid var(--line);border-radius:3px;padding:1px 6px;margin-left:6px;vertical-align:2px}
.cx{margin:8px 0;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.cx .chd{display:flex;justify-content:space-between;gap:8px;padding:6px 10px;background:var(--chip);font-size:.78rem}
.cx .cr{display:grid;grid-template-columns:3.4em 3.3em 1fr 3.3em 3.4em;gap:4px;align-items:center;padding:4px 10px;border-top:1px solid var(--line);font-size:.8rem;font-family:var(--mono)}
.cx .cr b{font-weight:500;color:var(--ink)}
.cx .cr b:last-child{text-align:right}
.cx .cr span{text-align:center;font-family:var(--body);color:var(--ink-2);min-width:0}
i.rk{font-style:normal;font-size:.68rem;text-align:center;border-radius:3px;padding:1px 3px;background:var(--chip);color:var(--ink-2);white-space:nowrap}
i.rk.g{background:color-mix(in srgb,var(--ok) 22%,transparent);color:var(--ok);font-weight:600}
i.rk.r{background:color-mix(in srgb,var(--bad) 20%,transparent);color:var(--bad);font-weight:600}
i.rk.y{background:color-mix(in srgb,#e0a800 20%,transparent)}
p.cst{margin:6px 0;font-size:.84rem;color:var(--ink-2)}
@media (max-width:420px){.cx .cr{grid-template-columns:3.1em 3em 1fr 3em 3.1em;padding:4px 6px;font-size:.74rem}}
"""
