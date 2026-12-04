"""Extract NYC price statistics from rate snapshots for simulator calibration.

Computes the distribution of best-available (min across OTAs) nightly rates
per (hotel, stay_date, snapshot_date), overall and by stay-date day-of-week.

Usage:
    python scripts/price_stats.py     # -> data/calibration/nyc_price_stats.json
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAP_DIR = REPO_ROOT / "data" / "snapshots"
OUT = REPO_ROOT / "data" / "calibration" / "nyc_price_stats.json"

DOW_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]


def pct(a: list[float], q: float) -> float:
    return round(float(np.percentile(a, q)), 2)


def main() -> int:
    best: dict[tuple, float] = defaultdict(lambda: float("inf"))
    for f in sorted(glob.glob(str(SNAP_DIR / "*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["city"] != "NYC":  # stats calibrate the NYC simulator only
                    continue
                k = (r["hotel_key"], r["stay_date"], r["snapshot_date"])
                best[k] = min(best[k], float(r["nightly_rate"]))
    if not best:
        print(f"No snapshots in {SNAP_DIR}", file=sys.stderr)
        return 1

    overall = list(best.values())
    by_dow: dict[str, list[float]] = defaultdict(list)
    for (_, stay, _), p in best.items():
        by_dow[DOW_NAMES[date.fromisoformat(stay).weekday()]].append(p)

    dow_medians = {d: pct(v, 50) for d, v in by_dow.items() if v}
    med = float(np.median(overall))
    stats = {
        "n_observations": len(overall),
        "snapshot_files": len(list(SNAP_DIR.glob("*.csv"))),
        "best_rate_usd": {
            "p5": pct(overall, 5), "p25": pct(overall, 25),
            "median": pct(overall, 50), "p75": pct(overall, 75),
            "p95": pct(overall, 95), "p99": pct(overall, 99),
        },
        "dow_median_usd": {d: dow_medians.get(d) for d in DOW_NAMES},
        "dow_multiplier": {
            d: round(v / med, 3) for d, v in dow_medians.items()
        },
        "note": (
            "Best available rate = min across OTAs per (hotel, stay_date, "
            "snapshot_date); comp-set-wide distribution, NYC, Aug 2026 onward."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
