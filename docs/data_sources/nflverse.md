# nflverse data

Market Hawk reads three nflverse datasets, all from GitHub releases of
[nflverse-data](https://github.com/nflverse/nflverse-data):

| dataset | loader | seasons | used for |
|---|---|---|---|
| schedules `games.csv` | `nfl_market.data.games` | 1999 onward | games, scores, label times |
| play-by-play `play_by_play_<season>.parquet` | `nfl_market.data.nflverse_ext` | 1999 onward | EPA team form, QB dropbacks and EPA |
| injuries `injuries_<season>.parquet` | `nfl_market.data.nflverse_ext` | 2009 onward | pre-game QB status |
| participation `pbp_participation_<season>.parquet` | `nfl_market.data.nflverse_charting` | 2018 onward (coverage tags) | exploratory matchup features only (`scripts/experiments/matchup_backtest.py`) |

2025 (the locked holdout) is never downloaded. Play-by-play is reduced to small panels on download and the raw
file deleted; everything lives under `data/raw/` (gitignored). Build or refresh the panels with:

```bash
python -m nfl_market.data.nflverse_ext --last-season 2026 --refresh 2026
```

`scripts/price_slate.py` refreshes the live season's panels itself before fitting a v2 model (`--no-refresh` to skip).

## Licence and attribution

nflverse data is released under CC-BY 4.0. FTN charting is CC-BY-SA 4.0; the participation file's coverage tags come from NFL Next Gen Stats for 2018-2022 and from FTN for 2023 on, and are used only in the exploratory matchup backtest (not in any production model). Attribution:
"Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0." The underlying NFL data belongs to its owners.
No nflverse data is committed to this public repo; only aggregate results are. Pro-Football-Reference-derived
nflverse tables (snap counts, PFR advanced stats) are not used.

## Timing caveats

- Play-by-play updates nightly after games; stat corrections land by Thursday. Features only use games whose
  `label_available_at_utc` (Wednesday noon ET after kickoff) is before T.
- Injury `date_modified` is missing in 2009 and from 2025 on; nflverse overwrites the live season's file in
  place with no history. Forward pricing uses the report as fetched at pricing time, which is legitimate, but a
  later backtest of 2026 would see final reports.
- Fix (from 2026-11-26): `.github/workflows/capture-injuries.yml` snapshots the live injury file at a few set times a week (Wed-Sat about 6 PM ET, Sun 10 AM and 12 PM ET, Mon and Thu 2 PM ET)
  (`nfl_market.data.injury_snapshots`). It stores a copy only when the content changed, under `injuries/` on the
  `market-data` branch (plaintext, CC-BY), with our own `captured_at_utc`. `nflverse_ext.download` gives each
  report row without `date_modified` the time of the first snapshot that contained it (`report_time_source =
  snapshot_first_seen`). Rows no snapshot saw stay untimed and count as available (`missing`). That covers
  2026 weeks before the first snapshot. To use the snapshots locally:

  ```bash
  git fetch origin market-data && git worktree add ../market-data FETCH_HEAD
  export NFLMI_INJURY_SNAPSHOTS=../market-data/injuries
  python -m nfl_market.data.nflverse_ext --last-season 2026 --refresh 2026
  ```

- Depth charts need no snapshot: nflverse `depth_charts_<season>` (2025 format onward) keeps every update with
  its own `dt` timestamp (841,190 rows for 2026 on 2026-11-26). They are not used as features yet.
