"""Research only: bet the under on every outdoor game the bad-weather rule flags, 2018-2024.

Flag = day-ahead Open-Meteo forecast (jma_gsm, *_previous_day1) wind >= 15 mph or rain/snow >= 1 mm over the
window starting at the kickoff hour. Line = nflverse ``total_line`` (close-like, capture time unknown). Bets at
-110: win +0.909 u, loss -1 u, push 0. 2025 holdout not read. 95% CI by Wilson (hit rate) and game bootstrap (units).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import numpy as np
import pandas as pd

import weather_backtest as wb
from nfl_market.data.games import load_games

games = load_games(include_weather=True)
games = games[games.season.between(2018, 2024) & (games.game_type == "REG") if "game_type" in games else
              games.season.between(2018, 2024)].reset_index(drop=True)
lines = wb.load_nflverse_lines().set_index("game_id")["total_line"]
g = games.set_index("game_id")
total = (g.home_score + g.away_score).dropna()
rng = np.random.default_rng(0)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - s) / d, (c + s) / d


def row(name, ids):
    ids = [i for i in ids if i in total.index and pd.notna(lines.get(i))]
    t, l = total[ids].to_numpy(), lines.reindex(ids).to_numpy()
    res = np.where(t < l, 0.909, np.where(t > l, -1.0, 0.0))
    dec = res != 0
    w, n = int((res > 0).sum()), int(dec.sum())
    lo, hi = wilson(w, n)
    boot = [rng.choice(res, len(res)).sum() / len(res) for _ in range(5000)]
    return {"games": name, "bets": len(ids), "under W-L-P": f"{w}-{n - w}-{len(ids) - n}",
            "under hit %": round(100 * w / n, 1), "95% CI": f"{100 * lo:.1f}-{100 * hi:.1f}",
            "units": round(res.sum(), 1), "ROI %": round(100 * res.mean(), 1),
            "ROI 95% CI": f"{100 * np.percentile(boot, 2.5):.1f} to {100 * np.percentile(boot, 97.5):.1f}",
            "line - actual": round(float((l - t).mean()), 2)}


out = []
for h in (3, 4):
    wb.set_fc_hours(h)
    f = wb.forecast_features(games)
    o = f.wx_outdoor == 1
    wind = o & (f.wx_wind >= 15)
    rain = o & (f.wx_precip == 1)
    lbl = "first 3 h" if h == 3 else "whole game"
    out += [row(f"flagged ({lbl})", f.index[(wind | rain).fillna(False)]),
            row(f"  rain/snow ({lbl})", f.index[rain.fillna(False)]),
            row(f"  wind 15+ ({lbl})", f.index[wind.fillna(False)])]
    if h == 3:
        base = set(f.index[(wind | rain).fillna(False)])
    else:
        allf = set(f.index[(wind | rain).fillna(False)])
        out.append(row("  only flagged by whole game", sorted(allf - base)))
    out.append(row(f"all outdoor with forecast ({lbl})", f.index[(o & f.wx_wind.notna()).fillna(False)]))
for s in range(2018, 2025):
    ids = [i for i in allf if g.at[i, "season"] == s]
    out.append(row(f"whole-game flagged, {s}", ids))
print(wb.md(pd.DataFrame(out)))
