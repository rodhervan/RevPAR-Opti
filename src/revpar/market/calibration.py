"""Sanity-calibration of the logit price coefficient from comp-set dispersion.

We observe competitor PRICES (daily snapshots) but not market SHARES, so
beta_p cannot be estimated as a choice model proper. Instead we pin its
SCALE to the price dispersion a customer actually faces within one stay
night in the comp set:

    beta_p = k / sigma_robust,      sigma_robust = IQR / 1.349

so that a price premium of one robust standard deviation multiplies a
hotel's choice odds by exp(-k) (k = 1 -> ~0.37). The robust scale is used
because the raw cross-hotel std is inflated by the luxury tail, which
reflects quality differentiation (captured by beta_q * tier), not price
sensitivity. This is a documented, reproducible scale choice — not a
structural estimate — and is reported as such (docs/rl_market_model.md §4.3).
"""

from __future__ import annotations

import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

IQR_TO_SIGMA = 1.349  # IQR of a normal = 1.349 sigma

# Last snapshot day used by the frozen Stage 2 calibration, validation and companion
# test (2026-09-21). Later files (2026-09-22, 2026-09-25, ...) are kept in
# data/snapshots but excluded so the stored results regenerate exactly.
SNAPSHOT_CUTOFF = "2026-09-21"


def snapshot_files(repo: Path, cutoff: str = SNAPSHOT_CUTOFF) -> list[str]:
    """Snapshot CSVs (NYC and Portugal) dated on or before the cutoff."""
    files = sorted(glob.glob(str(repo / "data" / "snapshots" / "*.csv")))
    return [f for f in files if Path(f).name[:10] <= cutoff]


def beta_price_from_dispersion(prices_by_night: list[list[float]], k: float = 1.0,
                               min_hotels: int = 20) -> dict:
    """Derive beta_p from within-night cross-hotel price spreads."""
    iqrs, stds, meds = [], [], []
    for v in prices_by_night:
        if len(v) < min_hotels:
            continue
        a = np.asarray(v, dtype=float)
        iqrs.append(np.percentile(a, 75) - np.percentile(a, 25))
        stds.append(a.std())
        meds.append(np.median(a))
    if not iqrs:
        raise ValueError("no nights with enough hotels to measure dispersion")
    iqr = float(np.median(iqrs))
    sigma_robust = iqr / IQR_TO_SIGMA
    beta = round(k / sigma_robust, 5)
    return {
        "beta_price": beta,
        "k": k,
        "sigma_robust_usd": round(sigma_robust, 2),
        "within_night_iqr_usd": round(iqr, 2),
        "within_night_std_usd": round(float(np.median(stds)), 2),
        "median_price_usd": round(float(np.median(meds)), 2),
        "n_nights": len(iqrs),
        "odds_ratio_per_100usd": round(float(np.exp(-100.0 * beta)), 6),
    }


def prices_by_night_from_snapshots(snapshot_dir: str | Path, city: str = "NYC") -> list[list[float]]:
    """Best available rate per hotel, grouped by (stay_date, snapshot_date)."""
    best: dict[tuple, float] = defaultdict(lambda: float("inf"))
    for f in sorted(glob.glob(str(Path(snapshot_dir) / "*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["city"] != city:
                    continue
                key = (r["hotel_key"], r["stay_date"], r["snapshot_date"])
                best[key] = min(best[key], float(r["nightly_rate"]))
    nights: dict[tuple, list[float]] = defaultdict(list)
    for (_, stay, snap), p in best.items():
        nights[(stay, snap)].append(p)
    return list(nights.values())
