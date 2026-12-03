"""Does the identity of the starting QB explain swings in a team's passing form? (research only)

For every team-game (2012-2024 regular seasons) the swing is the team's pass EPA per dropback minus its mean over the
previous 3-4 games of the same season. On games where the starter changed, we regress the swing on the known quality
gap between the new and old starter (each QB's EPA per dropback over his previous 16 games, shrunk with 200
pseudo-dropbacks, as-of that game), then check whether the gap still shows two games later (persistence).

    python scripts/experiments/form/qb_swing.py     # -> docs/results/experiments/form_qb_swing.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR, ROOT  # noqa: E402
from nfl_market.data.games import FRANCHISE_MAP  # noqa: E402
from ratings import Obs  # noqa: E402


def main():
    obs = Obs(seasons=list(range(2011, 2025)))
    g = obs.g
    qb = pd.read_parquet(ROOT / "data" / "raw" / "nflverse_ext" / "qb_game.parquet")
    qb["team"] = qb["team"].replace(FRANCHISE_MAP)
    qb = qb.merge(g[["game_id", "kickoff"]], on="game_id").sort_values(["player_id", "kickoff"])

    def prior(d):
        ce = d["qb_epa"].shift(1).rolling(16, min_periods=1).sum()
        cd = d["dropbacks"].shift(1).rolling(16, min_periods=1).sum()
        return (ce / (cd + 200)).fillna(0)

    qb["prior"] = qb.groupby("player_id", group_keys=False).apply(prior, include_groups=False)
    st = qb.sort_values(["dropbacks", "player_id"], ascending=[False, True]).drop_duplicates(["game_id", "team"])
    rows = []
    for hc, yc in (("hi", "h_pass_y"), ("ai", "a_pass_y")):
        rows.append(pd.DataFrame({"game_id": g["game_id"], "team": [obs.teams[i] for i in g[hc]], "season": g["season"],
                                  "k": g["kickoff"], "y": g[yc], "gt": g["game_type"]}))
    d = pd.concat(rows).query("gt == 'REG' and season >= 2012")
    d = d.merge(st[["game_id", "team", "player_id", "prior"]], on=["game_id", "team"], how="left").sort_values(["team", "season", "k"])
    grp = d.groupby(["team", "season"])
    d["prev_qb"] = grp["player_id"].shift(1)
    d["old_prior"] = grp["prior"].shift(1)       # old starter's quality as of his last start (previous game)
    d["chg"] = d["prev_qb"].notna() & (d["player_id"] != d["prev_qb"])
    d["dq"] = d["prior"] - d["old_prior"]
    d["prev4"] = grp["y"].transform(lambda x: x.shift(1).rolling(4, min_periods=3).mean())
    d["dev"] = d["y"] - d["prev4"]
    for k in (1, 2, 3):      # later games measured against the pre-change baseline (mean of the 4 games before the change)
        d[f"y_k{k}"] = d.groupby(["team", "season"])["y"].shift(-k)
        d[f"same_k{k}"] = d.groupby(["team", "season"])["player_id"].shift(-k) == d["player_id"]
        d[f"dev_k{k}"] = d[f"y_k{k}"] - d["prev4"]
    out = {"n_team_games": int(d["dev"].notna().sum()), "n_changes": int((d["chg"] & d["dev"].notna()).sum()),
           "swing_sd_all": float(d["dev"].std()), "swing_sd_change": float(d.loc[d["chg"], "dev"].std()),
           "swing_sd_nochange": float(d.loc[~d["chg"], "dev"].std())}
    for lab, col in (("same_game", "dev"), ("next_game", "dev_k1"), ("two_games_later", "dev_k2"), ("three_games_later", "dev_k3")):
        x = d[d["chg"] & d[col].notna() & d["dq"].notna()]
        if col != "dev":
            x = x[x[f"same_k{col[-1]}"]]          # only where the new starter is still the starter
        m = sm.OLS(x[col], sm.add_constant(x["dq"])).fit(cov_type="HC1")
        out[lab] = {"n": int(len(x)), "slope": float(m.params["dq"]), "se": float(m.bse["dq"]),
                    "ci": [float(m.params["dq"] - 1.96 * m.bse["dq"]), float(m.params["dq"] + 1.96 * m.bse["dq"])],
                    "r2": float(m.rsquared), "sd_dq": float(x["dq"].std())}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_qb_swing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
