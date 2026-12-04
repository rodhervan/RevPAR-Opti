"""Calibrate demand shapes from the 119k-booking dataset and save parameters.

Usage:
    python scripts/calibrate_demand.py
Writes data/calibration/demand_parameters.json and prints a summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from revpar.demand.calibration import calibrate

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOKINGS = REPO_ROOT / "Data_Gathering" / "data" / "hotel_bookings.csv"
OUT = REPO_ROOT / "data" / "calibration" / "demand_parameters.json"


def main() -> int:
    params = calibrate(BOOKINGS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(params, indent=2), encoding="utf-8")

    e = params["elasticity"]
    print(f"rows used: {params['source']['rows_used']:,} "
          f"of {params['source']['rows_raw']:,} "
          f"({params['source']['arrival_window'][0]} .. "
          f"{params['source']['arrival_window'][1]})")
    for scope in ("pooled", "city", "resort"):
        r = e["naive_ols"][scope]
        print(f"elasticity naive-OLS [{r['scope']}]: {r['elasticity']} "
              f"(se {r['std_error']}, n={r['n_cells']})  [endogeneity demo only]")
    w = e["within_stay_night"]
    print(f"elasticity WITHIN stay-night: {w['elasticity']} "
          f"(se {w['std_error']}, n={w['n_cells']})")
    print("lead-time shares (pooled):", params["lead_time_profile"]["pooled"])
    print("cancellation overall:", params["cancellation"]["overall"])
    print("  by lead bucket:", params["cancellation"]["by_lead_bucket"])
    print("monthly multipliers (pooled):",
          params["seasonality"]["pooled"]["monthly"])
    print("DOW multipliers (pooled):",
          params["seasonality"]["pooled"]["day_of_week"])
    print(f"\nsaved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
