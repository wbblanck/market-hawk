"""Refresh only the Results section (and the "Final" tags) of the published picks page.

Fast path for use after games finish: no model refit, no odds. Reads the page HTML (as saved by
the Artifact tool), recomputes results from the slate JSON ledger plus nflverse final scores,
and writes the page back out. Paper bets only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

import matchup_context
import picks_results as pr
import scorecard_live as sc
import shadow_results as sr
from nfl_market.data.games import download_games


def strip_wrapper(h: str) -> str:
    """The Artifact tool saves a skeleton page around ours; keep only our document."""
    i = h.find("<!doctype html>", 10)
    return h[i:] if i > 0 else h


def update(page: str, picks_dir: str, now: pd.Timestamp, shadow_dir: str = sr.SHADOW_DIR) -> tuple[str, int]:
    scores = pd.read_csv(download_games(refresh=True))
    rows = pr.grade(pr.load_ledger(picks_dir), scores)
    stamp = now.astimezone(ZoneInfo("America/New_York")).strftime("%a %b %-d at %-I:%M %p ET")
    section = pr.results_html(rows, stamp)
    if pr.RESULTS_START in page:
        page = re.sub(re.escape(pr.RESULTS_START) + ".*?" + re.escape(pr.RESULTS_END), lambda m: section, page, flags=re.S)
    else:  # first time on an older page: put it before the table
        page = page.replace('<div class="tbl">', section + '\n<div class="tbl">', 1)
        if "--model" not in page:
            page = page.replace("</style>", pr.RESULTS_CSS + "</style>", 1)
    if sr.RACE_START in page and Path(shadow_dir).is_dir():
        race = sr.race_html(sr.load_rows(picks_dir, shadow_dir, scores), stamp, sr.season_record(shadow_dir, scores),
                            sr.tuesday_section(picks_dir, scores))
        page = re.sub(re.escape(sr.RACE_START) + ".*?" + re.escape(sr.RACE_END), lambda m: race, page, flags=re.S)
    if Path(shadow_dir).is_dir():  # "How the models compare": add each week once every game in it is final
        page = sc.replace_section(page, sc.scorecard_section(shadow_dir, scores))
    page = pr.update_fresh(page, now, len(rows))
    finals = {r["id"]: pr.final_span(r) for r in rows}

    def tag(m):
        gid = m.group(1)
        return f'<span class="final" data-game="{gid}">{"Final: " + finals[gid] if gid in finals else ""}</span>'

    page = re.sub(r'<span class="final" data-game="([^"]+)">[^<]*</span>', tag, page)

    def badge(m):
        gid = m.group(1)
        return f'<span class="tag st final" data-st="{gid}">Final</span>' if gid in finals else m.group(0)

    page = re.sub(r'<span class="tag st [a-z]+" data-st="([^"]+)">[^<]*</span>', badge, page)
    return page, len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks-dir", default="/mnt/project-files/market-hawk/picks")
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    pr.CTX = matchup_context.Context(matchup_context.load_pbp(now.year if now.month >= 3 else now.year - 1))
    page, n = update(strip_wrapper(Path(a.page).read_text()), a.picks_dir, now)
    Path(a.out).write_text(page)
    print(f"wrote {a.out}: {n} finished games graded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
