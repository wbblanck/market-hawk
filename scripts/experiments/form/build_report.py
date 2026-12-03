"""Build the recent-form report page (HTML) from the result JSON files.

    python scripts/experiments/form/build_report.py --out /path/recent_form_report.html [--pinnacle path.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import OUTDIR  # noqa: E402


def J(name):
    return json.loads((OUTDIR / name).read_text())


def f(x, d=2):
    return f"{x:.{d}f}"


def ci(c, d=2):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pinnacle", default=None)
    a = ap.parse_args()
    drift, sch, mkt, fwd = J("form_drift.json"), J("form_schemes.json"), J("form_market.json"), J("form_forward_2026.json")
    ev = J("form_events_signed.json")
    evj = J("form_events.json")
    qb = J("form_qb_swing.json")
    pin = json.loads(Path(a.pinnacle).read_text()) if a.pinnacle and Path(a.pinnacle).exists() else None

    # ---- chart data
    drows = []
    for v in drift:
        lab = v["label"].replace("(offence)", "· offence").replace("(defence)", "· defence")
        drows.append({"label": lab, "kind": "luck" if v["kind"] == "luck" else "skill", "q": v["q_over_sigma"],
                      "lo": v["q_over_sigma_ci"][0], "hi": v["q_over_sigma_ci"][1], "p": v["lr_p"]})
    order = ["S0 season to date", "S1 last 2 weeks", "S1 last 3 weeks", "S1 last 4 weeks", "S1 last 6 weeks", "S1 last 8 weeks",
             "S2 half-life 2 weeks", "S2 half-life 4 weeks", "S2 half-life 8 weeks", "S2 half-life 16 weeks",
             "S3 Kalman (estimated drift)", "S3b Kalman (drift = 0)"]
    nice = {"S0 season to date": "Season to date (baseline)", "S3 Kalman (estimated drift)": "State-space, drift estimated",
            "S3b Kalman (drift = 0)": "State-space, drift forced to 0"}
    srows = []
    for n in order:
        s = sch["schemes"][n]
        if n == "S0 season to date":
            srows.append({"label": nice[n], "grp": "base", "d": 0.0, "lo": 0.0, "hi": 0.0, "rmse": s["test"]["rmse"]})
            continue
        p = sch["paired"][f"{n} minus S0"]
        grp = "win" if n.startswith("S1") else ("exp" if n.startswith("S2") else "ss")
        lab = nice.get(n, n.replace("S1 last", "Last").replace("S2 half-life", "Half-life").replace(" weeks", " wk"))
        srows.append({"label": lab, "grp": grp, "d": p["d_mse"], "lo": p["d_mse_ci"][0], "hi": p["d_mse_ci"][1],
                      "rmse": s["test"]["rmse"]})
    data = {"drift": drows, "schemes": srows}

    def row(cells, th=False):
        t = "th" if th else "td"
        return "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in cells) + "</tr>"

    # scheme table
    st = [row(["Scheme", "RMSE 2018-24", "MAE", "RMSE 2021-24", "Change in squared error vs season to date (95% interval)"], True)]
    for n in order:
        s = sch["schemes"][n]
        lab = nice.get(n, n.replace("S1 last", "Last").replace("S2 half-life", "Half-life").replace("weeks", "weeks"))
        if n == "S0 season to date":
            d = "baseline"
        else:
            p = sch["paired"][f"{n} minus S0"]
            d = f"{p['d_mse']:+.2f} {ci(p['d_mse_ci'])}"
        st.append(row([lab, f(s["test"]["rmse"]), f(s["test"]["mae"]), f(s["test_21_24"]["rmse"]), d]))
    scheme_table = "<table>" + "".join(st) + "</table>"
    # forward 2026
    ft = [row(["Scheme", "Games (weeks 5-12)", "RMSE", "MAE"], True)]
    for n in ["S0 season to date", "S1 last 4 weeks", "S2 half-life 4 weeks", "S2 half-life 16 weeks", "S3 Kalman (estimated drift)"]:
        v = fwd["schemes"][n]["weeks_5plus"]
        ft.append(row([nice.get(n, n), v["n"], f(v["rmse"]), f(v["mae"])]))
    close_rmse = fwd["schemes"]["S0 season to date"].get("close_rmse")
    fwd_table = "<table>" + "".join(ft) + "</table>"
    # market table
    mt = [row(["Rating model", "Result vs close: slope [95%]", "Line move vs gap to the open: slope [95%]"], True)]
    for n in ["S0 season to date", "S1 last 4 weeks", "S2 half-life 16 weeks", "S3 Kalman (estimated drift)", "ridge_v3"]:
        a1, a2 = mkt["vs_close"][n]["slope"], mkt["vs_open_move"][n]["slope"]
        lab = nice.get(n, n.replace("S1 last", "Last").replace("S2 half-life", "Half-life").replace("weeks", "weeks"))
        mt.append(row([lab if n != "ridge_v3" else "Production model (ridge_v3)", f"{a1['coef']:+.2f} {ci(a1['ci'])}",
                       f"{a2['coef']:+.2f} {ci(a2['ci'])}"]))
    market_table = "<table>" + "".join(mt) + "</table>"
    g4 = mkt["form_gap"]["last 4 weeks - season to date"]
    g4r = g4["vs_ridge_v3"]["gap"]
    ghl = mkt["form_gap"]["half-life 4 weeks - season to date"]
    # events table
    e17, e24 = ev["2017"], ev["2024"]

    def evrow(label, key, comp, field, scale=1.0):
        a_, b_ = e17[comp]["count"], e24[comp]["count"]
        return a_, b_
    et = [row(["Event", "Fit on 2011-17 (estimate, 95% interval)", "Fit on 2011-24", "Likelihood-ratio test (2011-24)"], True)]
    p17, p24 = e17["pass"]["count"], e24["pass"]["count"]
    q17, q24 = e17["pass"]["count"]["profile"]["gamma_qb"], e24["pass"]["count"]["profile"]["gamma_qb"]
    et.append(row(["Starting QB changes (passing offence): share of the QB quality gap that shows up in the rating",
                   f"{p17['gamma']['gamma_qb']:.2f} {ci(q17['ci']) if q17['ci'] else ''}",
                   f"{p24['gamma']['gamma_qb']:.2f}", f"chi-square {q24['lr_zero']:.0f}"]))
    r17, r24 = e17["rush"]["count"], e24["rush"]["count"]
    et.append(row(["Starting QB changes (rushing offence)", f"{r17['gamma']['gamma_qb']:.2f}", f"{r24['gamma']['gamma_qb']:.2f}",
                   f"chi-square {r24['profile']['gamma_qb']['lr_zero']:.0f}"]))
    s24 = e24["pass"]["snap"]
    et.append(row(["Starters out on the injury report, snap-weighted (passing defence, EPA allowed per starter-equivalent)",
                   f"{e17['pass']['snap']['gamma']['gamma_inj_def'] * 0.01:+.3f}", f"{s24['gamma']['gamma_inj_def'] * 0.01:+.3f}",
                   f"chi-square {s24['profile']['gamma_inj_def']['lr_zero']:.0f}"]))
    et.append(row(["Starters out on the injury report, snap-weighted (rushing offence)",
                   f"{e17['rush']['snap']['gamma']['gamma_inj_off'] * 0.01:+.3f}", f"{e24['rush']['snap']['gamma']['gamma_inj_off'] * 0.01:+.3f}",
                   f"chi-square {e24['rush']['snap']['profile']['gamma_inj_off']['lr_zero']:.0f}"]))
    events_table = "<table>" + "".join(et) + "</table>"
    dr = lambda e, c: (e[c]["base"]["lr_drift"], e[c]["count"]["lr_drift_given_events"], e[c]["count"]["p_drift_given_events"])
    d17p, d24p = dr(e17, "pass"), dr(e24, "pass")
    # pinnacle block
    pin_html = "<p>The Pinnacle run did not return a result in time; the other 2026 checks above still stand.</p>"
    if pin:
        rows = [row(["Rating model", "Games", "Line move vs rating gap to the open: slope (se)", "Result vs rating gap to the close: slope (se)"], True)]
        for n, v in pin["schemes"].items():
            m_, r_ = v["all"]["move_slope"], v["all"]["result_slope"]
            rows.append(row([nice.get(n, n.replace("S1 last", "Last").replace("S2 half-life", "Half-life")), v["all"]["n"],
                             f"{m_['coef']:+.2f} ({m_['se']:.2f})", f"{r_['coef']:+.2f} ({r_['se']:.2f})"]))
        gaps = [row(["Rating (minus the season-to-date rating)", "Gap predicts line move: coef (se)", "Gap predicts result vs close: coef (se)"], True)]
        for n, v in pin["schemes"].items():
            if "gap_move" in v["all"]:
                gm, gr = v["all"]["gap_move"], v["all"]["gap_result"]
                gaps.append(row([nice.get(n, n.replace("S1 last", "Last").replace("S2 half-life", "Half-life")),
                                 f"{gm['gap_coef']:+.2f} ({gm['gap_se']:.2f})", f"{gr['gap_coef']:+.2f} ({gr['gap_se']:.2f})"]))
        pin_html = (f"<p>{pin['n_games']} played 2026 games have a Pinnacle open and close in the tick history. Pinnacle opened a median "
                    f"{pin['median_open_hours_before']:.0f} hours before kickoff, usually before the previous week's last games, so a move can reflect "
                    f"those results (only {pin['n_clean_open']} games opened after the previous week had started, too few to split out). Pinnacle's close "
                    f"missed results by an RMSE of {pin['pinnacle_close_rmse']:.2f} points. Standard errors are clustered by week (12 clusters), so treat them as optimistic.</p>"
                    "<div class='tw'><table>" + "".join(rows) + "</table></div>"
                    "<div class='tw'><table>" + "".join(gaps) + "</table></div>"
                    "<p>Every rating's gap to the open predicts a small part of the move (about 0.05 to 0.10 of the gap), as in 2018 to 2024. "
                    "No rating predicts results against the close; the slopes are negative, and for the short-memory ratings clearly so. "
                    "The recent-form gap has a negative coefficient against the result in 2026 (more so with the 4-week half-life), the same sign as in 2018 to 2024 and in the production model's own errors. "
                    "That points, weakly, to the market and our model both leaning slightly too hard on recent games. It is one season, several comparisons, and no individual test was pre-registered as a lead, so it is a candidate for a forward test and nothing more.</p>")
    html = TEMPLATE
    repl = {
        "@@DATA@@": json.dumps(data),
        "@@SCHEME_TABLE@@": scheme_table, "@@FWD_TABLE@@": fwd_table, "@@MARKET_TABLE@@": market_table,
        "@@EVENTS_TABLE@@": events_table, "@@PIN@@": pin_html,
        "@@S0RMSE@@": f(sch["schemes"]["S0 season to date"]["test"]["rmse"]),
        "@@L4RMSE@@": f(sch["schemes"]["S1 last 4 weeks"]["test"]["rmse"]),
        "@@L4D@@": f"{sch['paired']['S1 last 4 weeks minus S0']['d_mse']:+.1f}",
        "@@L4CI@@": ci(sch["paired"]["S1 last 4 weeks minus S0"]["d_mse_ci"], 1),
        "@@HL16D@@": f"{sch['paired']['S2 half-life 16 weeks minus S0']['d_mse']:+.2f}",
        "@@HL16CI@@": ci(sch["paired"]["S2 half-life 16 weeks minus S0"]["d_mse_ci"]),
        "@@S3D@@": f"{sch['paired']['S3 Kalman (estimated drift) minus S0']['d_mse']:+.2f}",
        "@@S3CI@@": ci(sch["paired"]["S3 Kalman (estimated drift) minus S0"]["d_mse_ci"]),
        "@@S3RMSE@@": f(sch["schemes"]["S3 Kalman (estimated drift)"]["test"]["rmse"]),
        "@@MKTRMSE@@": f(mkt["market_rmse"]), "@@NGAMES@@": str(mkt["n_games"]),
        "@@GAP4@@": f"{g4r['coef']:+.2f}", "@@GAP4CI@@": ci(g4r["ci"]),
        "@@GAPHLMOVE@@": f"{ghl['close_minus_open']['gap']['coef']:+.2f}", "@@GAPHLMOVECI@@": ci(ghl["close_minus_open"]["gap"]["ci"]),
        "@@GAPHLRES@@": f"{ghl['vs_close']['gap']['coef']:+.2f}", "@@GAPHLRESCI@@": ci(ghl["vs_close"]["gap"]["ci"]),
        "@@GAP4MOVE@@": f"{g4['close_minus_open']['gap']['coef']:+.2f}", "@@GAP4MOVECI@@": ci(g4["close_minus_open"]["gap"]["ci"]),
        "@@WFB@@": f(g4["wf_ridge_plus_gap"]["mae_before"], 3), "@@WFA@@": f(g4["wf_ridge_plus_gap"]["mae_after"], 3),
        "@@QBSLOPE@@": f(qb["same_game"]["slope"]), "@@QBCI@@": ci(qb["same_game"]["ci"]),
        "@@QBR2@@": f(100 * qb["same_game"]["r2"], 1), "@@QBN@@": str(qb["n_changes"]),
        "@@QBNEXT@@": f(qb["next_game"]["slope"]), "@@QBNEXTCI@@": ci(qb["next_game"]["ci"]),
        "@@QB3@@": f(qb["three_games_later"]["slope"]), "@@QB3CI@@": ci(qb["three_games_later"]["ci"]),
        "@@DRIFT17@@": f"{d17p[0]:.1f} to {d17p[1]:.1f}", "@@DRIFT24@@": f"{d24p[0]:.1f} to {d24p[1]:.1f}",
        "@@FWDCLOSE@@": f(close_rmse) if close_rmse else "n/a",
    }
    for k, v in repl.items():
        html = html.replace(k, v)
    Path(a.out).write_text(html)
    print("wrote", a.out, len(html))


TEMPLATE = Path(__file__).with_name("report_template.html").read_text()

if __name__ == "__main__":
    main()
