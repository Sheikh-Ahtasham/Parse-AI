"""Restaurant rules and date resolution.

The reservation API is the only source of truth here. Opening rules come from
GET /restaurant, and capacity only ever comes from GET /availability -- nothing
about which tables are free is baked into this file or the prompt.

The awkward part is that the API can only answer a point query: "is this exact
date and time free?". There is no endpoint that lists which dates it holds. So
when a caller says "Friday" without a date, we walk that weekday forward a few
weeks and ask about each one until the API stops returning INVALID_SLOT. It is
a workaround for a missing endpoint, and it is bounded and cached so a call
never spends more than a few requests on it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .api_client import APIError, LumaReservationClient
from .config import RESTAURANT_TZ

logger = logging.getLogger("luma.calendar")

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# How many weeks forward to look for a bare weekday before giving up.
MAX_WEEKS_AHEAD = 6

# Used only to test whether the API holds *any* data for a date. The API checks
# the date before the time, so a known-good time is enough to probe with.
PROBE_TIME = "18:00"


@dataclass(frozen=True)
class RestaurantRules:
    name: str
    timezone: str
    hours: str
    slot_minutes: int
    max_party_size: int

    @classmethod
    def fallback(cls) -> RestaurantRules:
        return cls("Luma Bistro", "America/Los_Angeles", "Tue-Sun 17:00-22:00; Mon closed", 30, 8)


async def load_rules(client: LumaReservationClient) -> RestaurantRules:
    try:
        data = await client.restaurant()
    except APIError as exc:
        logger.warning("could not load restaurant rules, using defaults: %s", exc)
        return RestaurantRules.fallback()

    return RestaurantRules(
        name=data.get("name", "Luma Bistro"),
        timezone=data.get("timezone", "America/Los_Angeles"),
        hours=data.get("hours", ""),
        slot_minutes=int(data.get("slot_minutes", 30)),
        max_party_size=int(data.get("max_standard_party_size", 8)),
    )


def today() -> date:
    return datetime.now(tz=RESTAURANT_TZ).date()


class DateResolver:
    """Turns "Friday" into a date the reservation system can actually serve."""

    def __init__(self, client: LumaReservationClient) -> None:
        self._client = client
        self._bookable: dict[str, bool] = {}
        self._times: dict[str, list[str]] = {}

    async def service_times_on(self, day: str, grid: list[str]) -> list[str]:
        """Which of the candidate seating times the API will actually accept.

        Only called after a time is rejected, so the cost lands on the rare path
        rather than on every booking.
        """
        if day in self._times:
            return self._times[day]

        found: list[str] = []
        for candidate in grid:
            try:
                await self._client.availability(day, candidate, 1)
                found.append(candidate)
            except APIError as exc:
                if exc.code != "INVALID_SLOT":
                    raise
        self._times[day] = found
        return found

    async def is_bookable(self, day: str) -> bool:
        if day in self._bookable:
            return self._bookable[day]
        try:
            await self._client.availability(day, PROBE_TIME, 1)
            self._bookable[day] = True
        except APIError as exc:
            # INVALID_SLOT means the system holds nothing for that date. Any
            # other failure is about the request or the network, so we must not
            # conclude the date is unbookable.
            if exc.code == "INVALID_SLOT":
                self._bookable[day] = False
            else:
                raise
        return self._bookable[day]

    async def resolve_weekday(self, weekday: str, *, after: date | None = None) -> str | None:
        """Next occurrence of a weekday that the API holds capacity data for."""
        index = WEEKDAYS.get(weekday.strip().lower())
        if index is None:
            return None

        cursor = after or today()
        days_ahead = (index - cursor.weekday()) % 7 or 7
        candidate = cursor + timedelta(days=days_ahead)

        for _ in range(MAX_WEEKS_AHEAD):
            if await self.is_bookable(candidate.isoformat()):
                return candidate.isoformat()
            candidate += timedelta(days=7)

        logger.info("no bookable %s within %d weeks", weekday, MAX_WEEKS_AHEAD)
        return None
