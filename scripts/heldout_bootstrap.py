"""Sampling width of the four held-out New York statistics against their tolerance bands
(pre-registration §29, "Sampling width of the held-out statistics", 2026-12-01; advisor A3).

The frozen empirical tape (captures up to the calibration cutoff) is resampled by stay night, and by hotel for
V2-V4, and the statistics are recomputed with the frozen code of scripts/validate_market.py. Nothing is re-decided:
the bands are those of the pre-registration.
Usage : python scripts/heldout_bootstrap.py [B]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import validate_market as vm  # noqa: E402

warnings.filterwarnings("ignore")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
LATE = ("6-10", "3-5", "0-2")


def stats(tape: pd.DataFrame, with_v1: bool = True) -> dict:
    m = vm.moments_from_tape(tape, min_hotels_disp=15)
    d = m["direction_by_bucket"]
    out = {"V2": d["11-20"]["share_up"],
           "V3": float(np.nanmedian([d.get(b, {}).get("median_pct", np.nan) for b in LATE])),
           "V4": m["sellout_share"]}
    if with_v1:
        out["V1"] = vm.matched_dispersion(tape)["11-20"]["iqr_over_median"]
    return out


def resample(groups: dict, keys: list, col: str, rng) -> pd.DataFrame:
    """Cluster bootstrap: draw whole nights (or hotels) with replacement, each draw relabelled as a new cluster."""
    parts = []
    for i, k in enumerate(rng.choice(len(keys), len(keys))):
        parts.append(groups[keys[k]].assign(**{col: f"b{i:04d}"}))
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    tape = vm.empirical_tape()
    point = stats(tape)
    bands = {"V1": (0.65 * point["V1"], 1.35 * point["V1"]), "V2": (0.50, 0.70), "V3": (-0.05, 0.02),
             "V4": (0.02, 0.10)}
    rng = np.random.default_rng(0)
    draws = {}
    for col, v1 in (("night", True), ("hotel", False)):
        groups = {k: g for k, g in tape.groupby(col)}
        keys = list(groups)
        draws[col] = pd.DataFrame([stats(resample(groups, keys, col, rng), v1) for _ in range(B)])
        print(col, "clusters", len(keys), flush=True)
    rows = []
    for k in ("V1", "V2", "V3", "V4"):
        lo, hi = bands[k]
        r = {"statistic": k, "new_york": point[k], "band_lo": lo, "band_hi": hi}
        for col in ("night", "hotel"):
            if k in draws[col]:
                a, b = np.percentile(draws[col][k], [2.5, 97.5])
                r.update({f"{col}_lo": a, f"{col}_hi": b, f"{col}_inside": bool(lo <= a and b <= hi),
                          f"{col}_band_over_ci": (hi - lo) / (b - a) if b > a else np.inf})
        rows.append(r)
    out = pd.DataFrame(rows)
    path = ROOT / "data" / "results" / "heldout_bootstrap.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(f"B = {B}; hotels {tape.hotel.nunique()}, nights {tape.night.nunique()}, rows {len(tape)}")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("saved", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
