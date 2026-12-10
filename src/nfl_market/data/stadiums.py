"""Stadium locations (nflverse ``stadium_id`` -> latitude / longitude) for weather lookups.

Only outdoor stadiums need weather. ``STADIUMS`` lists the open-air venues with coordinates (to ~0.001 degrees,
public sources); ``ROOFED_STADIUMS`` lists the dome and retractable-roof venues, which are skipped (a retractable
roof's position is decided on game day). A venue in neither list is *unknown*: :func:`venue_kind` says so instead
of guessing that it is indoors. Buffalo's new Highmark Stadium (2026) is across the road from the old one and keeps
``BUF00`` (coordinates not moved: ~0.3 mi, far below a forecast grid cell).

International venues (checked against nflverse ``games.csv`` 2018-2026 on 2026-12-10):

* nflverse labels four open-air venues "dome" or "open" (MEL00, MUN01, PAR00, RIO00). Their pitch is not covered
  (Stade de France's roof "protects the spectators without covering the playing field"), so they are listed in
  ``STADIUMS`` and that list wins over the nflverse roof label (:func:`venue_kind`).
* the 2025 neutral-site games (Dublin, London x2, Berlin, Madrid, Sao Paulo) carry the *home team's* stadium in
  ``games.csv``, and one 2026 London game carries ``JAX00`` with the stadium name "Tottenham Hotspur Stadium".
  :func:`resolve_venue` fixes the second kind from the stadium name for live weather lookups; 2025 rows are left
  as they are (locked holdout season).
* ``DUB00`` and ``BER00`` are this repo's own ids for Croke Park and the Berlin Olympiastadion: nflverse has not
  used an id for either (so far they can only be reached through :data:`VENUE_NAME_ALIASES`).
"""
from __future__ import annotations

import pandas as pd

STADIUMS: dict[str, tuple[float, float]] = {
    "BAL00": (39.2780, -76.6227),   # M&T Bank Stadium
    "BOS00": (42.0909, -71.2643),   # Gillette Stadium
    "BUF00": (42.7738, -78.7870),   # Highmark Stadium
    "CAR00": (35.2258, -80.8528),   # Bank of America Stadium
    "CHI98": (41.8623, -87.6167),   # Soldier Field
    "CIN00": (39.0955, -84.5161),   # Paycor Stadium
    "CLE00": (41.5061, -81.6995),   # Huntington Bank Field
    "DEN00": (39.7439, -105.0201),  # Empower Field at Mile High
    "FRA00": (50.0686, 8.6455),     # Deutsche Bank Park, Frankfurt
    "GER00": (48.2188, 11.6247),    # Allianz Arena, Munich
    "GNB00": (44.5013, -88.0622),   # Lambeau Field
    "JAX00": (30.3239, -81.6373),   # EverBank Stadium
    "KAN00": (39.0489, -94.4839),   # Arrowhead Stadium
    "LAX97": (33.8644, -118.2611),  # StubHub Center / Dignity Health Sports Park
    "LAX99": (34.0141, -118.2879),  # LA Memorial Coliseum
    "LON00": (51.5560, -0.2796),    # Wembley Stadium
    "LON01": (51.4560, -0.3415),    # Twickenham Stadium
    "LON02": (51.6043, -0.0664),    # Tottenham Hotspur Stadium
    "MEX00": (19.3029, -99.1505),   # Estadio Azteca / Banorte
    "MIA00": (25.9580, -80.2389),   # Hard Rock Stadium
    "MIN98": (44.9765, -93.2245),   # TCF Bank Stadium (2014-15)
    "NAS00": (36.1665, -86.7713),   # Nissan Stadium
    "NYC01": (40.8135, -74.0745),   # MetLife Stadium
    "OAK00": (37.7516, -122.2005),  # Oakland Coliseum
    "PHI00": (39.9008, -75.1675),   # Lincoln Financial Field
    "PIT00": (40.4468, -80.0158),   # Acrisure Stadium
    "SAO00": (-23.5453, -46.4742),  # Arena Corinthians, Sao Paulo
    "SDG00": (32.7831, -117.1196),  # Qualcomm Stadium
    "SEA00": (47.5952, -122.3316),  # Lumen Field
    "SFO01": (37.4030, -121.9700),  # Levi's Stadium
    "TAM00": (27.9759, -82.5033),   # Raymond James Stadium
    "WAS00": (38.9077, -76.8645),   # Northwest Stadium
    # international venues first used (or relabelled by nflverse) in 2026
    "MEL00": (-37.8199, 144.9832),  # Melbourne Cricket Ground (nflverse roof "dome": wrong, open-air)
    "MUN01": (48.2188, 11.6247),    # Allianz Arena, Munich (2026 id; 2022 / 2024 games used GER00; roof "dome": wrong)
    "PAR00": (48.9245, 2.3602),     # Stade de France (nflverse roof "dome": wrong, pitch uncovered)
    "RIO00": (-22.9122, -43.2312),  # Maracana, Rio de Janeiro (nflverse roof "open")
    # repo-internal ids, no nflverse id seen yet (2025 games sit under the home team's id)
    "BER00": (52.5146, 13.2398),    # Olympiastadion, Berlin
    "DUB00": (53.3604, -6.2510),    # Croke Park, Dublin
}

# Dome and retractable-roof venues (nflverse roof "dome" / "closed" / "open"): never weather-checked. Lets a blank
# nflverse roof (seen for some live-season games) at these ids count as indoors, while a blank roof at an id in
# neither list is reported as unknown.
ROOFED_STADIUMS: frozenset[str] = frozenset({
    "ATL97",  # Mercedes-Benz Stadium (retractable)
    "DAL00",  # AT&T Stadium (retractable)
    "DET00",  # Ford Field
    "HOU00",  # NRG Stadium (retractable)
    "IND00",  # Lucas Oil Stadium (retractable)
    "LAX01",  # SoFi Stadium
    "MAD01",  # Santiago Bernabeu (retractable)
    "MIN01",  # U.S. Bank Stadium
    "NOR00",  # Superdome
    "PHO00",  # State Farm Stadium (retractable)
    "VEG00",  # Allegiant Stadium
})
ROOF_LABELS = frozenset({"dome", "closed", "open", "retractable"})

# lower-case fragments of the nflverse ``stadium`` name -> venue id, for games whose stadium_id is the home team's
# (see module doc); an alias is applied only when its coordinates differ from those of the listed id.
VENUE_NAME_ALIASES: tuple[tuple[str, str], ...] = (
    ("tottenham", "LON02"), ("wembley", "LON00"), ("twickenham", "LON01"),
    ("allianz arena", "MUN01"), ("deutsche bank park", "FRA00"), ("croke park", "DUB00"),
    ("olympiastadion", "BER00"), ("arena corinthians", "SAO00"), ("maracan", "RIO00"),
    ("stade de france", "PAR00"), ("melbourne cricket", "MEL00"), ("azteca", "MEX00"), ("banorte", "MEX00"),
    ("bernab", "MAD01"),
)


def _text(x) -> str:
    return "" if x is None or pd.isna(x) else str(x).strip().lower()


def resolve_venue(stadium_id, stadium_name=None):
    """Venue id for a game: its nflverse ``stadium_id``, unless the stadium name says it was played elsewhere."""
    name = _text(stadium_name)
    for frag, vid in VENUE_NAME_ALIASES:
        if frag in name:
            if vid == stadium_id or (vid in STADIUMS and STADIUMS.get(stadium_id) == STADIUMS[vid]):
                return stadium_id
            return vid
    return stadium_id


def resolve_venues(raw_games: pd.DataFrame) -> pd.Series:
    """game_id -> venue id for nflverse ``games.csv`` rows (``game_id``, ``stadium_id``, optional ``stadium``)."""
    g = raw_games.drop_duplicates("game_id")
    names = g["stadium"] if "stadium" in g else pd.Series(None, index=g.index)
    ids = [resolve_venue(s, n) for s, n in zip(g["stadium_id"], names)]
    return pd.Series(ids, index=g["game_id"].to_numpy(), name="stadium_id")


def venue_kind(stadium_id, roof) -> str:
    """"outdoor", "roofed" (dome or retractable: skipped) or "unknown" (not enough to say).

    The ``STADIUMS`` list wins over the nflverse roof label; an nflverse roof "outdoors" counts as outdoor even at an
    id without coordinates (the caller reports the missing coordinates); a dome / retractable label means roofed;
    a blank roof is settled by the id lists, and an id in neither list is "unknown".
    """
    r = _text(roof)
    if stadium_id in STADIUMS or r == "outdoors":
        return "outdoor"
    if r in ROOF_LABELS or stadium_id in ROOFED_STADIUMS:
        return "roofed"
    return "unknown"
