"""Stadium locations (nflverse ``stadium_id`` -> latitude / longitude) for weather lookups.

Only outdoor stadiums need weather; dome and retractable-roof stadiums are listed by roof type in nflverse
``games.csv``. Coordinates are the stadium centre to ~0.001 degrees (public sources). Buffalo's new Highmark
Stadium (2026) is across the road from the old one and keeps ``BUF00``.
"""
from __future__ import annotations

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
}
