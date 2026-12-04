# Data directory

## Collected data (this pipeline)

### `hotel_universe.csv` — the tracked hotel panel
One row per hotel per source (`hotel_key` is the TripAdvisor `g<geo>-d<hotel>`
identifier used by Xotelo). Three markets:

| city | hotels | added | why |
|---|---|---|---|
| `NYC` | 73 (71 active) | 2026-08-06 | Primary market: price environment + anchors |
| `LIS` | 35 | 2026-08-24 | Lisbon — market of the *city hotel* in the Antonio et al. (2019) demand dataset (the dataset is anonymized; these are the market's comp set, not the specific hotel) |
| `ALG` | 35 | 2026-08-24 | Algarve resorts — market of the dataset's *resort hotel* |

The Portuguese markets let the transferred demand shapes be validated against
current prices from their own source markets. All rates still requested in USD
for cross-market comparability.

| column | meaning |
|---|---|
| `city` | Market code (`NYC`) |
| `source` | Rate provider this key belongs to (`xotelo`) |
| `hotel_key` | Provider-specific hotel identifier |
| `hotel_name` | Display name (from TripAdvisor) |
| `active` | `1` = harvested daily; `0` = excluded (kept for history) |

Do **not** remove rows once collection has started — set `active=0` instead, so
historical snapshots keep joining cleanly.

### `snapshots/YYYY-MM-DD.csv` — daily rate snapshots
Written by `scripts/harvest.py` (locally or via the `Daily rate snapshot`
GitHub Action). One row per (hotel, stay date, OTA). Files are rewritten if
the harvest re-runs the same day (idempotent). **One file per market group
per day** (since 2026-08-24):

- `YYYY-MM-DD.csv` — NYC (historical naming unchanged; older files under
  this name are NYC-only and are never modified after their day)
- `YYYY-MM-DD_portugal.csv` — Lisbon (`LIS`) + Algarve (`ALG`)

Rows are sorted by (city, hotel_key, stay_date, ota_code) for stable diffs.

| column | meaning |
|---|---|
| `snapshot_date` | UTC date the prices were observed |
| `source` | Provider (`xotelo`) |
| `city`, `hotel_key`, `hotel_name` | From the universe file |
| `stay_date`, `check_out` | Stay window quoted (1 night by default) |
| `lead_time_days` | `stay_date − snapshot_date` in days; grid: 1, 3, 7, 14, 30, 60, 90 |
| `nights`, `adults` | Quote parameters (1 / 1 by default) |
| `ota_code`, `ota_name` | Channel quoting the price (Booking.com, Agoda, Trip.com, …) |
| `nightly_rate` | Price per night in `currency` (whole-stay price ÷ nights) |
| `tax` | Tax amount if the provider reports it (often empty) |
| `currency` | Always requested as `USD` — comparable by construction |
| `fetched_at_utc` | Request timestamp |

Repeated daily snapshots of the same `stay_date` at decreasing `lead_time_days`
form the **booking curve** for that hotel-night — the core dataset for the thesis.

### `rates.sqlite` — derived, gitignored
Built by `python scripts/build_db.py` from all snapshot CSVs
(primary key `(snapshot_date, source, hotel_key, stay_date, ota_code)`).
Rebuild any time; never commit.

## Known caveats
- Rates are the *lowest available* per OTA for the default occupancy (1 adult,
  1 night) — room-type mix is not observable through Xotelo.
- Xotelo is a free, scraper-backed service (its search/list endpoints moved to
  RapidAPI in 2026). Treat it as best-effort: the harvester tolerates partial
  failures, and the source interface (`revpar.data_gathering.sources.base`)
  is designed so SerpAPI Google Hotels can be added as a second provider.
- Missing hotels on a given day ≠ sold out. Xotelo returning no rates can mean
  sold out, delisted, or a scrape miss. Sell-out inference needs care.

## Market and calibration data

### `market/nyc_events.csv` — NYC demand-event calendar (2026-08 → 2026-12)
Verified holidays, sports, conferences, and cultural events that move Manhattan
hotel demand, one source URL per row (compiled 2026-08-18). Key stretch for the
thesis window: US Open → NYFW → **UNGA high-level week (Sep 22–28**, historically
Manhattan's largest ADR spike) → NYC Marathon (Nov 1) → Thanksgiving (100th
Macy's parade) → Christmas/NYE. Join to snapshots on `stay_date` ∈
[start_date, end_date].

### `market/nyc_market_series.csv` — public NYC occupancy/ADR/RevPAR anchors
Fully sourced compilation (one source URL per row, nothing interpolated) of
CoStar/STR-derived NYC market figures from the NY State Comptroller's July 2026
hotel report and public CoStar/STR press releases. Primary calibration anchor:
**2025 NYC = 84.1% occupancy / $333.71 ADR / $280.71 RevPAR**. Lineage, caveats,
and known gaps in `market/nyc_market_notes.md`. Serves as the STR substitute
unless SHARE Center access materializes.

### `calibration/demand_parameters.json` — demand shapes from the 119k bookings
Output of `python scripts/calibrate_demand.py` (module:
`src/revpar/demand/calibration.py`), estimated on Antonio et al. (2019):

- **Elasticity**: within-stay-night estimate **−0.383** (se 0.035) — identified
  from price variation along each night's booking curve with hotel × stay-night
  fixed effects. The naive OLS (+0.13) is retained in the file as evidence of
  price–demand simultaneity; do NOT use it for simulation. Recommended
  simulation sweep: −0.4 … −2.0 (estimate ↔ hotel-literature range).
- **Lead-time arrival profile**: booking shares per lead bucket (43% book 90+
  days out; buckets aligned with the snapshot grid).
- **Cancellation hazard**: 37.5% overall, monotone in lead time (7.6% for
  0–1 day lead → 50.8% for 90+).
- **Seasonality**: monthly and day-of-week multipliers (mean 1), pooled and
  per source hotel.

## Legacy datasets (pre-pipeline, kept in `Data_Gathering/data/`)
- `hotel_bookings.csv` — Antonio, de Almeida & Nunes (2019), 119,390 bookings,
  two Portuguese hotels, arrivals 2015–2017. The project's demand-side dataset.
- `hotel_prices.csv`, `hotels.db` — 24-row Amadeus test snapshot (2026-02-05);
  superseded by this pipeline. Amadeus Self-Service was shut down 2026-07-17.
- `booking_hotel.csv`, `tripadvisor_room.csv` — unrelated Kaggle scrapes;
  scheduled for deletion in the phase-2 cleanup.
