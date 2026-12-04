"""Table 4 of the WSC paper in fixed-customer mode (advisor item A5.2: fixed-customer mode as the main mode).

Per base market, on the 200 fixed-customer test nights (HPC/results/crn/<preset>/policies.csv, 30 seeds):
lagged PPO against the best fixed price (with the USD gain per night), the pacing rule and the NYC path; VIC lagged
and VIC full (seeds paired by index). Two-level bootstrap (training seeds, then nights); rules are deterministic.
Output: HPC/results/crn/table4_fixed_customer.csv and a markdown table.
Usage : python scripts/table4_fixed_customer.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CRN = REPO / "HPC" / "results" / "crn"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
B = 4000


def ci(A, Bm, rng, paired):
    n, out = A.shape[1], np.empty(B)
    for i in range(B):
        s = rng.integers(0, len(A), len(A))
        sb = s if paired else rng.integers(0, len(Bm), len(Bm))
        idx = rng.integers(0, n, n)
        out[i] = A[s][:, idx].mean() / Bm[sb][:, idx].mean() - 1
    return (float(A.mean() / Bm.mean() - 1), *np.quantile(out, [0.025, 0.975]))


def main() -> int:
    rows = []
    for c in CELLS:
        p = pd.read_csv(CRN / c / "policies.csv").drop_duplicates(["policy", "regime", "seed", "seed_id"])
        nights = sorted(p.seed_id.unique())
        m = lambda pol, reg: p[(p.policy == pol) & (p.regime == reg)].pivot_table(  # noqa: E731
            index="seed", columns="seed_id", values="profit")[nights].to_numpy()
        rng = np.random.default_rng(zlib.crc32(("t4" + c).encode()))
        lag, bl, fu = m("PPO", "lagged"), m("PPO", "blind"), m("PPO", "full")
        fixed = [x for x in p.policy.unique() if x.startswith("Fixed best")][0]
        F, P, N = m(fixed, "rule"), m("Pace rule", "rule"), m("Empirical replay", "rule")
        r = {"preset": c, "best_fixed": fixed, "lagged": lag.mean(), "fixed": F.mean(),
             "usd": lag.mean() - F.mean()}
        for k, ref, paired in (("fixed", F, False), ("pace", P, False), ("nyc", N, False)):
            r.update(zip((f"vs_{k}", f"vs_{k}_lo", f"vs_{k}_hi"), ci(lag, ref, rng, paired)))
        k = min(len(lag), len(bl), len(fu))
        r.update(zip(("vic", "vic_lo", "vic_hi"), ci(lag[:k], bl[:k], rng, True)))
        r.update(zip(("vicf", "vicf_lo", "vicf_hi"), ci(fu[:k], bl[:k], rng, True)))
        r.update(zip(("full_vs_lag", "full_vs_lag_lo", "full_vs_lag_hi"), ci(fu[:k], lag[:k], rng, True)))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(CRN / "table4_fixed_customer.csv", index=False)
    f = lambda r, k: f"{100*r[k]:+.1f}% [{100*r[k+'_lo']:.1f}, {100*r[k+'_hi']:.1f}]"  # noqa: E731
    for _, r in df.iterrows():
        print(f"{r.preset:20s} {f(r,'vs_fixed')} | {r.usd:,.0f} | {100*r.vs_pace:+.1f}% | {100*r.vs_nyc:+.1f}% | "
              f"{f(r,'vic')} | {f(r,'vicf')} | full-lag {f(r,'full_vs_lag')} | lagged {r.lagged:,.0f} fixed {r.fixed:,.0f} {r.best_fixed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
