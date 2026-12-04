"""Calibrate the logit price coefficient from NYC comp-set price dispersion.

Usage: python scripts/calibrate_choice.py  -> data/calibration/choice_model_params.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from revpar.market.calibration import beta_price_from_dispersion, prices_by_night_from_snapshots

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "choice_model_params.json"


def main() -> int:
    nights = prices_by_night_from_snapshots(REPO / "data" / "snapshots", city="NYC")
    params = beta_price_from_dispersion(nights, k=1.0)
    params["source"] = "NYC comp-set daily snapshots, best available rate per hotel-night"
    params["rule"] = "beta_p = k / (IQR/1.349); k=1 -> one robust SD of price premium multiplies odds by e^-1"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(json.dumps(params, indent=2))
    print(f"saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
