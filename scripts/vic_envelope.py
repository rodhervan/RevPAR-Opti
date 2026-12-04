"""Learner-independent value of competitor information (exploratory, logged 2026-11-17 after §28).

VIC depends on the learner that measures it (a weak blind learner inflates it). This check takes, per market,
the best informed agent over every online learner trained in that regime against the best blind agent over every
learner, VIC_env = max_a Pi_a(lagged or full) / max_b Pi_b(blind) - 1. The bootstrap resamples each learner's
training seeds independently and the common test nights jointly, and re-selects both maxima in every replicate,
so the interval includes the selection. Standard mode, best checkpoints, test nights 70000-70199.

Writes HPC/results/algos/vic_envelope.csv and prints a table.
Usage: python scripts/vic_envelope.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_algos import CELLS, NAMES, RES, matrix  # noqa: E402
from analyze_hpc30 import load_episodes  # noqa: E402

B = 4000


def main() -> int:
    learners = {"PPO (ref)": load_episodes(RES / "hpc30", "best")}
    for space, name in NAMES.items():
        if (RES / "algos" / space / "episodes").exists():
            learners[name] = load_episodes(RES / "algos" / space, "best")
    rows = []
    for c in CELLS:
        for reg in ("lagged", "full"):
            arms = {r: {n: matrix(e, c, r) for n, e in learners.items()} for r in (reg, "blind")}
            arms = {r: {n: m for n, m in d.items() if m.size} for r, d in arms.items()}
            if not arms[reg] or not arms["blind"]:
                continue
            n = min(m.shape[1] for d in arms.values() for m in d.values())
            mean = {r: {k: m[:, :n].mean() for k, m in d.items()} for r, d in arms.items()}
            bi, bb = max(mean[reg], key=mean[reg].get), max(mean["blind"], key=mean["blind"].get)
            point = mean[reg][bi] / mean["blind"][bb] - 1
            rng = np.random.default_rng(zlib.crc32(f"env|{c}|{reg}".encode()))
            rep = np.empty(B)
            for i in range(B):
                idx = rng.integers(0, n, n)
                best = {}
                for r, d in arms.items():
                    best[r] = max(m[rng.integers(0, len(m), len(m))][:, idx].mean() for m in d.values())
                rep[i] = best[reg] / best["blind"] - 1
            lo, hi = np.quantile(rep, [0.025, 0.975])
            rows.append({"cell": c, "regime": reg, "best_informed": bi, "best_blind": bb,
                         "profit_informed": mean[reg][bi], "profit_blind": mean["blind"][bb],
                         "vic_env": point, "lo": lo, "hi": hi,
                         "learners_informed": len(arms[reg]), "learners_blind": len(arms["blind"])})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "algos" / "vic_envelope.csv", index=False)
    for r in rows:
        print(f"{r['cell']:<19} {r['regime']:<6} {r['vic_env']:+.1%} [{r['lo']:+.1%}, {r['hi']:+.1%}]  "
              f"best {r['best_informed']} ({r['learners_informed']}) vs blind {r['best_blind']} ({r['learners_blind']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
