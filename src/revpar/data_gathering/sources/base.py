"""Source-agnostic rate quote model and source interface.

Adding a new provider (e.g. SerpAPI Google Hotels) means implementing
``RateSource`` and mapping its per-source hotel identifier in the universe
file — nothing in the orchestrator changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True)
class RateQuote:
    """One OTA's nightly price for one hotel and one stay date."""

    ota_code: str  # provider's channel code, e.g. "BookingCom"
    ota_name: str  # display name, e.g. "Booking.com"
    nightly_rate: float
    tax: float | None
    currency: str


class RateSource(Protocol):
    """A provider that can quote rates for a hotel on a stay window."""

    name: str

    def fetch_rates(
        self, hotel_key: str, check_in: date, check_out: date
    ) -> list[RateQuote]:
        """Return all OTA quotes for the window; empty list if none.

        Raises SourceError on transport/API failure so the caller can decide
        whether to retry or record the miss.
        """
        ...


class SourceError(Exception):
    """Transport or API-level failure for a single request."""


class SourceUnavailable(RuntimeError):
    """The source as a whole returns no usable data (preflight probe failed).

    Raised before the full snapshot starts, so an upstream outage costs a few
    requests instead of a full run. Subclasses RuntimeError so callers that
    treat any failed snapshot as RuntimeError keep working.
    """
