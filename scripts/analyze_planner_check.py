"""Planner strength check (pre-registration §17.3): stronger variants of fair SAA vs fair SAA and §14 PPO.

On the fixed-customer nights 70000-70099 of the two §17.3 markets:
  - each variant vs fair SAA: paired by night, bootstrap over nights;
  - §14 lagged PPO (30 seeds) vs each planner: bootstrap over seeds, then nights.
Reading (§17.3): no variant beats fair SAA by >= 1% with the interval excluding 0 -> the §17.1 planner
is not materially under-powered; a variant that beats PPO where fair SAA did not revises that verdict.
Output: HPC/results/crn_planning/check_17_3.md
Usage : python scripts/analyze_planner_check.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
MARKETS = ["v2_medium_R0_kall", "v2_loose_R1_kall"]
NIGHTS = list(range(70_000, 70_100))
VARIANTS = ["SAA50 (justo)", "SAA50-3p (justo)", "SAA50-3p-riv (justo)"]
B = 4000


def ci(x: np.ndarray) -> str:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"{x.mean():+.2%} [{lo:+.2%}, {hi:+.2%}]"


def main() -> int:
    rng = np.random.default_rng(173)
    out = ["# Planner strength check (pre-registration §17.3)", "",
           "Fixed-customer nights 70000-70099. Differences are relative profit per night. "
           "Variant vs fair SAA: paired bootstrap over nights. PPO (§14 lagged, 30 seeds) vs planner: "
           "bootstrap over seeds, then nights.", ""]
    for p in MARKETS:
        pl = pd.read_csv(RES / "crn_planning" / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        pl = pl[pl.seed_id.isin(NIGHTS)].pivot_table(index="seed_id", columns="policy", values="profit")
        ag = pd.read_csv(RES / "crn" / p / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        ag = ag[(ag.policy == "PPO") & (ag.regime == "lagged") & ag.seed_id.isin(NIGHTS)]
        ppo = ag.pivot_table(index="seed", columns="seed_id", values="profit")[pl.index].to_numpy()  # seeds x nights
        n_s, n_n = ppo.shape
        out += [f"## {p} (PPO seeds: {n_s})", "",
                "| planner | profit/night | vs fair SAA [95% CI] | PPO vs planner [95% CI] |", "|---|---|---|---|"]
        base = pl["SAA (justo)"].to_numpy()
        for name in ["SAA (justo)"] + VARIANTS:
            v = pl[name].to_numpy()
            idx = rng.integers(0, n_n, (B, n_n))
            vs_saa = v[idx].mean(1) / base[idx].mean(1) - 1
            si = rng.integers(0, n_s, (B, n_s))
            ppo_b = np.array([ppo[s][:, i].mean() for s, i in zip(si, idx)])
            vs_ppo = ppo_b / v[idx].mean(1) - 1
            out.append(f"| {name} | {v.mean():,.0f} | {'—' if name == 'SAA (justo)' else ci(vs_saa)} | {ci(vs_ppo)} |")
        out.append(f"\nPPO profit/night on these nights: {ppo.mean():,.0f}.\n")
    path = RES / "crn_planning" / "check_17_3.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
