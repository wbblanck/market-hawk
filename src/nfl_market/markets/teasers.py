"""Six-point teaser legs that cross both 3 and 7: a separate paper tracker (Will, 2026-12-22).

Rule (Stanford Wong's, fixed 2026-12-22 before any tracked game): underdogs of +1.5 to +2.5 and favorites of -7.5 to -8.5, moved six points
our way. Backtest on nflverse closing lines, 2015-2024 plus 2026 weeks 1-15: 545-165 (76.8%); 2003 on: 854-276 (75.6%). A leg must win
73.9% to break even in a two-team teaser at -120 (``docs/results/experiments/plateau_analysis.md``).

The -120 price is an assumption, not a captured quote. No model picks these legs, and they never enter the model's record.
"""
from __future__ import annotations

POINTS = 6.0
ODDS = -120  # assumed two-team price
BREAK_EVEN = 0.739  # per leg at -120: (120 / 220) ** 0.5
BACKTEST = "545-165 (76.8%)"


def qualifies(line: float) -> bool:
    """``line`` is the team's own handicap (+2 = underdog by 2, -8 = favored by 8)."""
    return 1.5 <= line <= 2.5 or -8.5 <= line <= -7.5


def teaser_leg(home_spread: float | None) -> dict | None:
    """The qualifying side of one game, or None. ``home_spread`` is the home handicap. At most one side can qualify."""
    if home_spread is None:
        return None
    for sel, line in (("home", float(home_spread)), ("away", -float(home_spread))):
        if qualifies(line):
            return dict(market="spread", sel=sel, line=line, teased=line + POINTS)
    return None


def pair_legs(legs: list[dict]) -> list[tuple[dict, dict]]:
    """Two-team teasers from graded legs (keys week, kick, id): each week's legs in kickoff order, first with second, third with fourth.

    The order never depends on a result. A week's odd last leg is left out of the teasers but still counts in the leg record.
    """
    weeks: dict[int, list[dict]] = {}
    for x in sorted(legs, key=lambda x: (x["week"], x["kick"], x["id"])):
        weeks.setdefault(x["week"], []).append(x)
    return [(w[i], w[i + 1]) for w in weeks.values() for i in range(0, len(w) - 1, 2)]


def settle_pair(a: str, b: str) -> str:
    """Leg results to teaser result. A losing leg loses the teaser; otherwise a pushed leg refunds it (books differ on this)."""
    if "loss" in (a, b):
        return "loss"
    return "push" if "push" in (a, b) else "win"
