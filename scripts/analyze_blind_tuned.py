"""Blind-tuned PPO (pre-registration §29, advisor item R2), fixed-customer mode.

Per base market: VIC with both tuned agents = mean(lagged-tuned PPO, lagged) / mean(blind-tuned PPO, blind) - 1, next to
the reference VIC (reference PPO lagged / blind), and blind-tuned blind PPO against the reference blind PPO. Agents
trained with different settings are independent samples, so each one's seeds are resampled separately, then the common
nights (as in analyze_algos.py); the reference VIC pairs seeds by index (same settings, same seeds). Material as in §12.
Inputs HPC/results/crn_algos/{ppo,ppo_blind}/<preset>/policies.csv and HPC/results/crn/<preset>/policies.csv.
Output HPC/results/algos/blind_tuned.csv and a markdown table.
Usage : python scripts/analyze_blind_tuned.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
B = 4000


def mat(path: Path, policy: str, regime: str, nights=None) -> np.ndarray:
    p = pd.read_csv(path).drop_duplicates(["policy", "regime", "seed", "seed_id"])
    g = p[(p["policy"] == policy) & (p["regime"] == regime)]
    m = g.pivot_table(index="seed", columns="seed_id", values="profit")
    return m if nights is None else m[nights]


def ci(A, Bm, rng, paired):
    est = A.mean() / Bm.mean() - 1
    n, out = A.shape[1], np.empty(B)
    for i in range(B):
        sa = rng.integers(0, len(A), len(A))
        sb = sa if paired else rng.integers(0, len(Bm), len(Bm))
        idx = rng.integers(0, n, n)
        out[i] = A[sa][:, idx].mean() / Bm[sb][:, idx].mean() - 1
    lo, hi = np.quantile(out, [0.025, 0.975])
    return est, lo, hi


def fmt(e, lo, hi):
    return f"{100*e:+.1f}% [{100*lo:+.1f}, {100*hi:+.1f}]"


def main() -> int:
    rows = []
    for c in CELLS:
        rng = np.random.default_rng(zlib.crc32(c.encode()))
        tb = mat(RES / "crn_algos" / "ppo_blind" / c / "policies.csv", "PPO-tuned-blind", "blind")
        nights = sorted(tb.columns)
        tl = mat(RES / "crn_algos" / "ppo" / c / "policies.csv", "PPO-tuned", "lagged", nights).to_numpy()
        rl = mat(RES / "crn" / c / "policies.csv", "PPO", "lagged", nights).to_numpy()
        rb = mat(RES / "crn" / c / "policies.csv", "PPO", "blind", nights).to_numpy()
        tb = tb.to_numpy()
        r = {"preset": c, "nights": len(nights), "blind_tuned_mean": tb.mean(), "ref_blind_mean": rb.mean(),
             "tuned_lagged_mean": tl.mean(), "ref_lagged_mean": rl.mean()}
        r.update(zip(("vic_tuned", "vic_tuned_lo", "vic_tuned_hi"), ci(tl, tb, rng, paired=False)))
        k = min(len(rl), len(rb))
        r.update(zip(("vic_ref", "vic_ref_lo", "vic_ref_hi"), ci(rl[:k], rb[:k], rng, paired=True)))
        r.update(zip(("bt_vs_ref", "bt_vs_ref_lo", "bt_vs_ref_hi"), ci(tb, rb, rng, paired=False)))
        rows.append(r)
    df = pd.DataFrame(rows)
    out = RES / "algos" / "blind_tuned.csv"
    df.to_csv(out, index=False)
    print("| market | VIC, both tuned | material | VIC, reference | blind-tuned vs reference blind |")
    print("|---|---|---|---|---|")
    for r in rows:
        mat_ = "yes" if r["vic_tuned"] >= 0.03 and r["vic_tuned_lo"] > 0 else "no"
        print(f"| {r['preset']} | {fmt(r['vic_tuned'], r['vic_tuned_lo'], r['vic_tuned_hi'])} | {mat_} | "
              f"{fmt(r['vic_ref'], r['vic_ref_lo'], r['vic_ref_hi'])} | "
              f"{fmt(r['bt_vs_ref'], r['bt_vs_ref_lo'], r['bt_vs_ref_hi'])} |")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
