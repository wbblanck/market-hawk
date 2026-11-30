"""OddsPapi v4: Pinnacle line history for settled NFL games (pre-registration 20261130-open-lines-01).

Docs read 2026-11-30 (oddspapi.io/docs, llms.txt, get-fixtures, get-markets, get-historical-odds, errors):

* Base ``https://api.oddspapi.io/v4``; the key goes in the ``apiKey`` query parameter. Env ``ODDSPAPI_API_KEY``.
* ``/historical-odds?fixtureId=..&bookmakers=pinnacle%2B30`` does **not** use request quota (5 s minimum between
  calls; the free plan only serves settled fixtures). It cannot be called once the quota is used up.
* ``/tournaments``, ``/fixtures``, ``/markets`` cost 1 request each (rate limits 1 s / 2 s / 1 s). A call rejected
  with ``RATE_LIMITED`` still costs 1, so we always wait at least the documented interval.
* ``/account`` is free and reports usage; it is how the budget is enforced.
* Pinnacle on self-serve plans is ``pinnacle+30`` (30 s delay). NFL sportId = 14.
* Each spread or total line is its own ``marketId``; ``/markets`` maps it to ``handicap``, ``period``,
  ``marketType`` and outcome ids/names.

The quota is shared with Will's NFL_ATS and kmodel, so :class:`QuotaGuard` refuses any paid call that would take
Market Hawk past ``max_paid`` requests in this run, or leave fewer than ``floor`` remaining. Odds are never printed;
the caller encrypts what it writes (the repo is public and vendor terms forbid redistribution).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

BASE_URL = "https://api.oddspapi.io/v4"
KEY_ENVS = ("ODDSPAPI_API_KEY", "ODDS_PAPI")
PINNACLE = "pinnacle+30"
NFL_SPORT_ID = 14
#: minimum seconds between two calls of one endpoint (docs/errors rate-limit table), plus a margin
MIN_INTERVAL = {"historical-odds": 5.5, "fixtures": 2.5, "markets": 1.5, "tournaments": 1.5, "account": 1.5}
PAID = frozenset({"fixtures", "markets", "tournaments"})


class QuotaExceeded(RuntimeError):
    """A paid call was refused by our own guard (never sent)."""


class OddsPapiError(RuntimeError):
    def __init__(self, status: int, code: str | None, message: str):
        super().__init__(f"HTTP {status} {code or ''}: {message}")
        self.status, self.code = status, code


def api_key() -> str | None:
    for env in KEY_ENVS:
        if os.environ.get(env):
            return os.environ[env]
    return None


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dicts/lists -> {"a.b.0.c": value} (lower-case keys)."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{str(k).lower()}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(_flatten(v, f"{prefix}{i}."))
    else:
        out[prefix.rstrip(".")] = d
    return out


def numeric_fields(account: dict[str, Any]) -> dict[str, float]:
    """Only the numeric fields of an /account body (safe to log: never the key, email or other strings)."""
    out = {}
    for k, v in _flatten(account).items():
        if k.split(".")[-1] in ("api_key", "apikey", "email"):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    return out


USED_KEYS = ("requestsused", "usedrequests", "requests_used", "used_requests", "used", "usage", "requestcount",
             "request_count")
LIMIT_KEYS = ("requestlimit", "requestslimit", "request_limit", "requests_limit", "limit", "quota", "maxrequests",
              "max_requests")


def _usage_numbers(account: dict[str, Any]) -> tuple[int | None, int | None]:
    """(used, limit) from an /account body. The field names are not documented, so look for likely keys, preferring
    the current subscription's entry when subscriptions are listed."""
    flat = numeric_fields(account)
    cur = account.get("current_subscription_id") if isinstance(account, dict) else None
    subs = account.get("subscriptions") if isinstance(account, dict) else None
    prefer = None
    if isinstance(subs, list) and cur is not None:
        for i, s_ in enumerate(subs):
            if isinstance(s_, dict) and any(s_.get(k) == cur for k in ("id", "subscription_id", "subscriptionId")):
                prefer = f"subscriptions.{i}."
    elif isinstance(subs, list) and len(subs) == 1:
        prefer = "subscriptions.0."

    def pick(words):
        hits = [(k, v) for k, v in flat.items() if k.split(".")[-1] in words]
        if prefer:
            hits = [h for h in hits if h[0].startswith(prefer)] or hits
        for w in words:  # word order = preference
            for k, v in hits:
                if k.split(".")[-1] == w:
                    return int(v)
        return None

    return pick(USED_KEYS), pick(LIMIT_KEYS)


@dataclass
class QuotaGuard:
    max_paid: int = 20
    floor: int = 150
    paid_calls: int = 0
    used: int | None = None
    limit: int | None = None
    log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining(self) -> int | None:
        return None if self.used is None or self.limit is None else self.limit - self.used

    def update(self, account: dict[str, Any]) -> None:
        self.used, self.limit = _usage_numbers(account)

    def check_paid(self, endpoint: str) -> None:
        if self.paid_calls + 1 > self.max_paid:
            raise QuotaExceeded(f"{endpoint}: run cap {self.max_paid} paid requests reached")
        if self.remaining is None:
            raise QuotaExceeded(f"{endpoint}: remaining quota unknown (account usage not read); refusing paid call")
        if self.remaining - 1 < self.floor:
            raise QuotaExceeded(f"{endpoint}: {self.remaining} remaining - 1 < floor {self.floor}")


class OddsPapiClient:
    def __init__(self, key: str | None = None, guard: QuotaGuard | None = None, session=None, sleep=time.sleep,
                 clock=time.monotonic):
        self.key = key or api_key()
        if not self.key:
            raise RuntimeError("no OddsPapi key in env (ODDSPAPI_API_KEY)")
        self.guard = guard or QuotaGuard()
        self._session = session
        self._sleep, self._clock = sleep, clock
        self._last: dict[str, float] = {}

    def _http(self):
        if self._session is None:
            import httpx

            self._session = httpx.Client(timeout=60.0)
        return self._session

    def _wait(self, endpoint: str) -> None:
        gap = MIN_INTERVAL.get(endpoint, 2.5)
        last = self._last.get(endpoint)
        if last is not None:
            delay = gap - (self._clock() - last)
            if delay > 0:
                self._sleep(delay)

    def get(self, endpoint: str, **params) -> Any:
        if endpoint in PAID:
            self.guard.check_paid(endpoint)
        self._wait(endpoint)
        q = {k: v for k, v in params.items() if v is not None}
        q["apiKey"] = self.key
        for attempt in range(3):
            r = self._http().get(f"{BASE_URL}/{endpoint}", params=q)
            self._last[endpoint] = self._clock()
            if endpoint in PAID:
                self.guard.paid_calls += 1
            safe = {k: v for k, v in params.items() if k != "apiKey"}
            self.guard.log.append({"endpoint": endpoint, "params": safe, "status": r.status_code})
            if r.status_code == 200:
                return r.json()
            try:
                err = r.json().get("error", {})
            except Exception:  # noqa: BLE001
                err = {}
            code = err.get("code")
            if code == "RATE_LIMITED" and attempt < 2:
                if endpoint in PAID:
                    self.guard.check_paid(endpoint)
                self._sleep(max(float(err.get("retryMs", 1000)) / 1000.0, MIN_INTERVAL.get(endpoint, 2.5)))
                continue
            if r.status_code in (500, 503) and attempt < 2:
                self._sleep(10 * (attempt + 1))
                continue
            raise OddsPapiError(r.status_code, code, str(err.get("message") or r.text[:200]))
        raise OddsPapiError(429, "RATE_LIMITED", "gave up after retries")

    # ---------------------------------------------------------------- endpoints
    def account(self) -> dict[str, Any]:
        body = self.get("account")
        self.guard.update(body if isinstance(body, dict) else {})
        return body

    def tournaments(self, sport_id: int = NFL_SPORT_ID) -> list[dict]:
        return self.get("tournaments", sportId=sport_id)

    def markets(self) -> list[dict]:
        return self.get("markets", language="en")

    def fixtures(self, tournament_id: int, start: str, end: str, status_id: int | None = 2) -> list[dict]:
        return self.get("fixtures", tournamentId=tournament_id, statusId=status_id, **{"from": start, "to": end})

    def historical(self, fixture_id: str, bookmakers: str = PINNACLE) -> dict:
        return self.get("historical-odds", fixtureId=fixture_id, bookmakers=bookmakers)


# ------------------------------------------------------------------ parsing
def nfl_tournament_id(tournaments: list[dict]) -> int:
    """The NFL tournament among American-football tournaments (slug 'nfl' or name 'NFL')."""
    for t in tournaments:
        slug = str(t.get("tournamentSlug", "")).lower()
        name = str(t.get("tournamentName", "")).strip().lower()
        if slug == "nfl" or name in ("nfl", "national football league"):
            return int(t["tournamentId"])
    seen = [(t.get("tournamentId"), t.get("tournamentSlug"), t.get("tournamentName")) for t in tournaments][:20]
    raise ValueError(f"no NFL tournament in /tournaments?sportId=14: {seen}")


@dataclass(frozen=True)
class MarketDef:
    market_id: int
    market: str            # spread | total
    handicap: float
    period: str
    outcomes: dict[int, str]


#: full-game periods, in order of preference (American football lists 'result' = including overtime)
FULL_GAME_PERIODS = ("result", "fulltime")


def game_line_markets(markets: list[dict], sport_id: int = NFL_SPORT_ID) -> dict[int, MarketDef]:
    """marketId -> MarketDef for full-game spreads and totals (no player props, no team totals)."""
    out: dict[int, MarketDef] = {}
    by_period: dict[str, int] = {}
    for m in markets:
        if int(m.get("sportId", -1)) != sport_id or m.get("playerProp"):
            continue
        mtype = str(m.get("marketType", "")).lower()
        if mtype not in ("spreads", "totals"):
            continue
        period = str(m.get("period", "")).lower()
        by_period[period] = by_period.get(period, 0) + 1
        if period not in FULL_GAME_PERIODS:
            continue
        outs = {int(o["outcomeId"]): str(o["outcomeName"]) for o in m.get("outcomes", [])}
        out[int(m["marketId"])] = MarketDef(int(m["marketId"]), "spread" if mtype == "spreads" else "total",
                                            float(m.get("handicap", 0.0)), period, outs)
    periods = {d.period for d in out.values()}
    if len(periods) > 1:  # keep the preferred full-game period only, so one line is never listed twice
        keep = next(p for p in FULL_GAME_PERIODS if p in periods)
        out = {k: v for k, v in out.items() if v.period == keep}
    return out


TICK_COLUMNS = ["fixture_id", "game_id", "season", "week", "kickoff_utc", "home_team", "away_team",
                "p1_is_home", "market", "market_id", "handicap", "outcome_id", "outcome_name",
                "created_at_utc", "price", "limit", "active", "record_id"]


def parse_history(body: dict, defs: dict[int, MarketDef], game: dict[str, Any],
                  bookmaker: str = PINNACLE) -> pd.DataFrame:
    """Flatten one /historical-odds body into tick rows for full-game spreads and totals."""
    rows = []
    books = body.get("bookmakers") or body.get("bookmakerOdds") or {}
    markets = (books.get(bookmaker) or {}).get("markets") or {}
    for mid, mk in markets.items():
        d = defs.get(int(mid))
        if d is None:
            continue
        for oid, out in (mk.get("outcomes") or {}).items():
            players = out.get("players") or {}
            for rec in players.get("0", []) or []:
                rows.append({**game, "market": d.market, "market_id": d.market_id, "handicap": d.handicap,
                             "outcome_id": int(oid), "outcome_name": d.outcomes.get(int(oid), str(oid)),
                             "created_at_utc": rec.get("createdAt"), "price": rec.get("price"),
                             "limit": rec.get("limit"), "active": rec.get("active"), "record_id": rec.get("id")})
    df = pd.DataFrame(rows, columns=TICK_COLUMNS)
    if not df.empty:
        df["created_at_utc"] = pd.to_datetime(df["created_at_utc"], utc=True, format="ISO8601")
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["limit"] = pd.to_numeric(df["limit"], errors="coerce")
        df["active"] = df["active"].astype("boolean")
    return df


__all__ = ["BASE_URL", "NFL_SPORT_ID", "PINNACLE", "TICK_COLUMNS", "MarketDef", "OddsPapiClient", "OddsPapiError",
           "QuotaExceeded", "QuotaGuard", "api_key", "game_line_markets", "nfl_tournament_id", "parse_history"]
