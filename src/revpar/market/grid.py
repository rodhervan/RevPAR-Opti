"""Run names of the pre-registered Demand v2 grid (docs/preregistration_stage2.md §6).

Used to keep exploratory runs (§12) out of the frozen result files: anything
not in PREREG_RUNS is evaluated into the *_explore outputs instead.
"""

from __future__ import annotations

import re

RUN_RE = re.compile(r"^(v2_[A-Za-z0-9_]+?)_(blind|lagged|full|rms_only|no_rms|oracle)(?:_s(\d+))?$")


def run_name(preset: str, regime: str, seed: int) -> str:
    return f"{preset}_{regime}" + (f"_s{seed}" if seed else "")


def _prereg() -> frozenset[str]:
    runs = [run_name("v2_medium_R1", r, s) for s in (0, 1, 2) for r in ("blind", "full", "lagged")]
    for p in ("v2_medium_R0", "v2_tight_R1", "v2_tight_R0", "v2_loose_R1", "v2_loose_R0",
              "v2_medium_R1_sigma0", "v2_medium_R1_sigmahi"):
        runs += [run_name(p, r, s) for s in (0, 1) for r in ("blind", "full")]
    return frozenset(runs)


PREREG_RUNS = _prereg()
assert len(PREREG_RUNS) == 37
