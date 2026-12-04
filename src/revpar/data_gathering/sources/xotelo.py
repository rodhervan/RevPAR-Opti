"""Xotelo rate source (free, TripAdvisor-backed OTA rates).

API: https://data.xotelo.com/api/rates
Hotel keys are TripAdvisor identifiers, e.g. ``g60763-d93437`` (the g/d pair
in any TripAdvisor hotel URL). Rates come back per OTA (Booking.com, Agoda,
Trip.com, ...) as nightly prices for the requested window.

Caveat recorded 2026-08: Xotelo's search/list endpoints moved behind
RapidAPI; only /rates and /heatmap remain freely usable. The hotel universe
is therefore assembled from TripAdvisor URLs, not from Xotelo itself.
"""

from __future__ import annotations

import threading
import time
from datetime import date

import requests

from .base import RateQuote, SourceError

API_URL = "https://data.xotelo.com/api/rates"


class XoteloSource:
    name = "xotelo"

    def __init__(
        self,
        currency: str = "USD",
        adults: int = 1,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        session: requests.Session | None = None,
    ) -> None:
        self.currency = currency
        self.adults = adults
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # requests.Session is not thread-safe; the harvester runs concurrent
        # workers, so each thread gets its own session (unless one is injected,
        # in which case the caller owns thread-safety — used by tests).
        self._injected_session = session
        self._local = threading.local()

    @property
    def _session(self) -> requests.Session:
        if self._injected_session is not None:
            return self._injected_session
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def fetch_rates(
        self, hotel_key: str, check_in: date, check_out: date
    ) -> list[RateQuote]:
        params = {
            "hotel_key": hotel_key,
            "chk_in": check_in.isoformat(),
            "chk_out": check_out.isoformat(),
            "currency": self.currency,
            "adults": str(self.adults),
        }
        payload = self._get_with_retries(params, hotel_key)

        error = payload.get("error")
        if error:
            raise SourceError(f"{hotel_key}: API error: {error.get('message')}")

        result = payload.get("result") or {}
        rates = result.get("rates") or []
        currency = result.get("currency", self.currency)
        return [
            RateQuote(
                ota_code=str(r.get("code", "")),
                ota_name=str(r.get("name", "")),
                nightly_rate=float(r["rate"]),
                tax=float(r["tax"]) if r.get("tax") is not None else None,
                currency=currency,
            )
            for r in rates
            if r.get("rate") is not None
        ]

    def _get_with_retries(self, params: dict, hotel_key: str) -> dict:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.get(API_URL, params=params, timeout=self.timeout_s)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        raise SourceError(f"{hotel_key}: request failed after retries: {last_exc}")
