# NYC hotel market series — lineage notes

Compiled 2026-08-18 from public sources; every figure in `nyc_market_series.csv`
appears verbatim in its cited source — nothing interpolated or estimated.
Blank cells mean the source did not state that metric.

## Lineage

- **OSC (NY State Comptroller), "The Hotel Industry in New York City", July 2026
  (Report 6-2027)**: performance exhibits attributed to "NYC Tourism +
  Conventions; CoStar Inc; OSC analysis" — i.e., **CoStar/STR five-borough**
  figures. States full triplets for 2019, 2020, 2025 and occupancy for 2024.
  Does not print 2021–2023 values or 2024 ADR/RevPAR (unlabeled chart);
  deliberately not back-computed here.
- **CoStar/STR monthly press releases**: NYC appears in the Top-25-markets
  callouts, usually **occupancy only** — hence blank ADR/RevPAR in monthly rows.
- **2024 discrepancy**: OSC 84.2% vs CoStar year-end release 84.3% (revision/
  rounding). Both rows kept; pick one convention and cite it.
- **PwC Manhattan Lodging Index** rows are **Manhattan-only** — not comparable
  in level with five-borough rows; use for Manhattan-specific checks.
- Rows flagged "search-snippet verified" in the source name were confirmed via
  quoted snippets of paywalled/blocked pages, not full fetches — slightly lower
  confidence.

## Useful anchors for the simulator (all sourced in the CSV or below)

- **2025 NYC baseline: 84.1% occupancy, $333.71 ADR, $280.71 RevPAR** — the
  primary calibration anchor for Step B (demand-level pinning).
- Seasonal shape check: Jul 85.2% → Aug 86.0% → Sep 86.6% → Oct 89.4% (2025) —
  monotone into fall, consistent with US Open → NYFW → UNGA → Marathon.
- Inventory: OSC — 122,646 active rooms (~124k avg monthly 2025), 1,003 hotels
  (597 in Manhattan). NYC Comptroller Spotlight (Mar 2025, CoStar-sourced)
  counts ~135,000 total rooms as of 2024; the gap is active-vs-total counting.
- 2026 World Cup (context for July 2026 price levels; outside the snapshot
  window): HVS puts NYC's RevPAR gain at +23.5% (~$339M incremental rooms
  revenue); CoStar recorded a single-night record 95.7% / $610.48 / $584.32
  on 2026-07-18.
- US national FY2025 for scale: 62.3% / $160.54 / $100.02 (CoStar).

## Known gaps

No verified NYC annual triplet for 2021–2022; no verified exact 2024
ADR/RevPAR; Nov–Dec 2025 and Jan–May 2026 monthly NYC breakouts not stated in
fetchable CoStar releases. If STR SHARE Center access materializes, replace
this compilation with the official Trend series.

## Primary sources

- https://www.osc.ny.gov/files/reports/osdc/2026/pdf/nyc-hotel-industry-report-july-2026.pdf
- https://www.osc.ny.gov/press/releases/2026/07/dinapoli-nyc-hotel-industry-among-nations-largest-strongest
- https://www.costar.com/products/str-benchmark/resources/press-releases/us-hotels-report-first-full-year-occupancy-revpar
- https://comptroller.nyc.gov/wp-content/uploads/documents/March-2025-Spotlight-Tourism-1.pdf
- https://www.hvs.com/article/10529-how-the-2026-fifa-world-cup-changed-us-hotel-markets
- Monthly CoStar/STR releases via Hospitality Net / Hotel News Resource (URLs in the CSV)
