"""Snapshot orchestrator: hotel universe x lead-time grid -> daily CSV.

One row per (hotel, stay date, OTA). Output file is named after the UTC
snapshot date and is fully rewritten on re-run (idempotent for the day:
a partial failed run can simply be re-run).
"""

from __future__ import annotations

import csv
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .config import HarvestConfig
from .sources.base import RateSource, SourceError, SourceUnavailable

log = logging.getLogger(__name__)

CSV_FIELDS = [
    "snapshot_date",
    "source",
    "city",
    "hotel_key",
    "hotel_name",
    "stay_date",
    "check_out",
    "lead_time_days",
    "nights",
    "adults",
    "ota_code",
    "ota_name",
    "nightly_rate",
    "tax",
    "currency",
    "fetched_at_utc",
]


@dataclass(frozen=True)
class Hotel:
    city: str
    hotel_key: str
    hotel_name: str


def load_universe(path: Path, cities: tuple[str, ...] = ()) -> list[Hotel]:
    """Read the universe CSV; keep rows with active=1, optionally filter city."""
    hotels: list[Hotel] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("active", "1").strip() != "1":
                continue
            if cities and row["city"] not in cities:
                continue
            hotels.append(
                Hotel(
                    city=row["city"].strip(),
                    hotel_key=row["hotel_key"].strip(),
                    hotel_name=row["hotel_name"].strip(),
                )
            )
    if not hotels:
        raise ValueError(f"No active hotels loaded from {path}")
    return hotels


def stay_dates(snapshot: date, grid: tuple[int, ...]) -> list[tuple[int, date]]:
    return [(lt, snapshot + timedelta(days=lt)) for lt in grid]


def preflight(source: RateSource, hotels: list[Hotel], snapshot: date,
              grid: list[tuple[int, date]], n_probe: int, nights: int) -> None:
    """Probe a few hotels at one lead time; raise SourceUnavailable if the
    source returns no quotes for any of them.

    Probes are spread evenly across the universe (so both markets are hit) at
    the middle lead time of the grid. Request errors count as empty. The probe
    results are discarded; the full run fetches everything again.
    """
    if n_probe <= 0 or not hotels:
        return
    n_probe = min(n_probe, len(hotels))
    step = len(hotels) / n_probe
    probes = [hotels[int(k * step)] for k in range(n_probe)]
    lead_time, check_in = grid[len(grid) // 2]
    check_out = check_in + timedelta(days=nights)
    for hotel in probes:
        try:
            if source.fetch_rates(hotel.hotel_key, check_in, check_out):
                log.info("preflight ok: %s returned quotes at lead %d",
                         hotel.hotel_key, lead_time)
                return
        except SourceError as exc:
            log.warning("preflight %s: %s", hotel.hotel_key, exc)
    raise SourceUnavailable(
        f"Snapshot {snapshot}: preflight found no quotes for any of {n_probe} probe "
        f"hotels at lead {lead_time}; source '{source.name}' looks unavailable; "
        f"aborting before the full run."
    )


def harvest(
    source: RateSource,
    cfg: HarvestConfig,
    snapshot: date | None = None,
    limit_hotels: int | None = None,
) -> list[Path]:
    """Run one full snapshot. Returns the paths of the written CSVs
    (one per market suffix, e.g. 2026-08-24.csv + 2026-08-24_portugal.csv).

    Individual request failures are logged and skipped; the run only fails
    (raises) if it produced zero rows, so a scheduler shows it red.
    """
    snapshot = snapshot or datetime.now(timezone.utc).date()
    hotels = load_universe(cfg.universe_path, cfg.cities)
    if limit_hotels:
        hotels = hotels[:limit_hotels]
    grid = stay_dates(snapshot, cfg.lead_time_grid)

    preflight(source, hotels, snapshot, grid, cfg.preflight_hotels, cfg.nights)

    total_requests = len(hotels) * len(grid)
    log.info(
        "Snapshot %s: %d hotels x %d lead times = %d requests (%d workers)",
        snapshot, len(hotels), len(grid), total_requests, cfg.concurrency,
    )

    def harvest_hotel(hotel: Hotel) -> tuple[list[dict], int]:
        h_rows: list[dict] = []
        h_failures = 0
        for lead_time, check_in in grid:
            check_out = check_in + timedelta(days=cfg.nights)
            try:
                quotes = source.fetch_rates(hotel.hotel_key, check_in, check_out)
            except SourceError as exc:
                h_failures += 1
                log.warning("skip %s @%s: %s", hotel.hotel_key, check_in, exc)
                quotes = []
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for q in quotes:
                h_rows.append(
                    {
                        "snapshot_date": snapshot.isoformat(),
                        "source": source.name,
                        "city": hotel.city,
                        "hotel_key": hotel.hotel_key,
                        "hotel_name": hotel.hotel_name,
                        "stay_date": check_in.isoformat(),
                        "check_out": check_out.isoformat(),
                        "lead_time_days": lead_time,
                        "nights": cfg.nights,
                        "adults": cfg.adults,
                        "ota_code": q.ota_code,
                        "ota_name": q.ota_name,
                        "nightly_rate": q.nightly_rate,
                        "tax": q.tax if q.tax is not None else "",
                        "currency": q.currency,
                        "fetched_at_utc": fetched_at,
                    }
                )
            time.sleep(cfg.request_pause_s)
        return h_rows, h_failures

    rows: list[dict] = []
    failures = 0
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = [pool.submit(harvest_hotel, h) for h in hotels]
        for fut in as_completed(futures):
            h_rows, h_failures = fut.result()
            rows.extend(h_rows)
            failures += h_failures
            done += 1
            if done % 10 == 0 or done == len(hotels):
                log.info("progress: %d/%d hotels, %d rows, %d failed requests",
                         done, len(hotels), len(rows), failures)

    # Deterministic order regardless of worker completion order (stable git diffs)
    rows.sort(key=lambda r: (r["city"], r["hotel_key"], r["stay_date"], r["ota_code"]))

    if not rows:
        raise RuntimeError(
            f"Snapshot {snapshot} produced zero rows ({failures} failures) — aborting."
        )

    # One output file per market suffix ("" = the historical default file).
    by_suffix: dict[str, list[dict]] = {}
    for r in rows:
        by_suffix.setdefault(cfg.market_suffix.get(r["city"], ""), []).append(r)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    for suffix in sorted(by_suffix):
        out_path = cfg.output_dir / f"{snapshot.isoformat()}{suffix}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(by_suffix[suffix])
        log.info("wrote %d rows to %s", len(by_suffix[suffix]), out_path)
        out_paths.append(out_path)
    log.info("snapshot complete: %d rows, %d failed requests", len(rows), failures)
    return out_paths
