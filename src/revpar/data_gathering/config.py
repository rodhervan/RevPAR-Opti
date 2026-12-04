"""Configuration for the snapshot pipeline. Single source of truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repo root = three levels up from this file (src/revpar/data_gathering/).
REPO_ROOT = Path(__file__).resolve().parents[3]

# Days between snapshot date and stay date. Chosen to resolve the booking
# curve densely near arrival (where prices move most) and sparsely far out.
DEFAULT_LEAD_TIME_GRID = (1, 3, 7, 14, 30, 60, 90)


@dataclass(frozen=True)
class HarvestConfig:
    universe_path: Path = REPO_ROOT / "data" / "hotel_universe.csv"
    output_dir: Path = REPO_ROOT / "data" / "snapshots"
    lead_time_grid: tuple[int, ...] = DEFAULT_LEAD_TIME_GRID
    nights: int = 1  # 1-night stays -> rate IS the nightly rate
    adults: int = 1
    currency: str = "USD"  # constant currency -> comparable by construction
    request_pause_s: float = 0.8  # politeness delay between API calls (per worker)
    concurrency: int = 3          # parallel hotel workers; keep modest — free API
    max_retries: int = 2
    timeout_s: float = 60.0
    cities: tuple[str, ...] = field(default=())  # empty = all cities in universe
    # Preflight: probe this many hotels (spread across the universe) at one lead
    # time before the full run; if none returns a single quote, abort in about a
    # minute instead of burning a 45-minute run on an upstream outage. 0 disables.
    preflight_hotels: int = 5
    # Output-file suffix per city. Cities not listed write to the default
    # (unsuffixed) daily file — NYC keeps its historical naming untouched.
    market_suffix: dict = field(
        default_factory=lambda: {"LIS": "_portugal", "ALG": "_portugal"}
    )
