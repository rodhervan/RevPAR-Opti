"""Matched-model control (pre-registration §17.2): PPO trained against the estimated rival model.

PPO-modelo (rivals priced by the §17.1 RivalModel in training, evaluated in the true market) against
fair SAA, the strongest §17.3 planner and §14 PPO, on the fixed-customer nights 70000-70199
(70000-70099 for the §17.3 planner). Agents: bootstrap over seeds, then nights; planners: nights.
Reading (§17.2): PPO-modelo at or above fair SAA (interval not entirely below 0) in both markets ->
with identical knowledge of the rivals RL matches or beats SAA; below in either -> the §17.1 parity
relied on training against the true rivals.
Output: HPC/results/crn_algos/ppo_model/report.md
Usage : python scripts/analyze_matched_model.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
MARKETS = ["v2_medium_R0_kall", "v2_loose_R1_kall"]
B = 4000


def agents(path: Path, label: str, nights) -> np.ndarray:
    d = pd.read_csv(path, usecols=["policy", "regime", "seed", "seed_id", "profit"])
    d = d[(d.policy == label) & (d.regime == "lagged") & d.seed_id.isin(nights)]
    return d.pivot_table(index="seed", columns="seed_id", values="profit")[list(nights)].to_numpy()


def boot_ratio(a: np.ndarray, b: np.ndarray | None, plan: np.ndarray | None, rng) -> np.ndarray:
    """a: seeds x nights (agent); b: seeds x nights (second agent, independent) or plan: nights."""
    n = a.shape[1]
    out = np.empty(B)
    for k in range(B):
        i = rng.integers(0, n, n)
        x = a[rng.integers(0, a.shape[0], a.shape[0])][:, i].mean()
        y = b[rng.integers(0, b.shape[0], b.shape[0])][:, i].mean() if b is not None else plan[i].mean()
        out[k] = x / y - 1
    return out


def fmt(x: np.ndarray, point: float) -> str:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"{point:+.2%} [{lo:+.2%}, {hi:+.2%}]"


def main() -> int:
    rng = np.random.default_rng(172)
    out = ["# Matched-model control (pre-registration §17.2)", "",
           "PPO-modelo: PPO with the §14 settings trained against rivals priced by the estimated rate-shopper "
           "model, evaluated in the true market. Fixed-customer nights; positive = PPO-modelo earns more.", "",
           "| market | PPO-modelo seeds | profit/night | vs fair SAA | vs strongest §17.3 planner (100 nights) | vs §14 PPO |",
           "|---|---|---|---|---|---|"]
    for p in MARKETS:
        nights = list(range(70_000, 70_200))
        pm = agents(RES / "crn_algos" / "ppo_model" / p / "policies.csv", "PPO-modelo", nights)
        ppo = agents(RES / "crn" / p / "policies.csv", "PPO", nights)
        pl = pd.read_csv(RES / "crn_planning" / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        pl = pl.pivot_table(index="seed_id", columns="policy", values="profit")
        saa = pl.loc[nights, "SAA (justo)"].to_numpy()
        n100 = list(range(70_000, 70_100))
        strong = pl.loc[n100, ["SAA50 (justo)", "SAA50-3p (justo)", "SAA50-3p-riv (justo)"]]
        best_name = strong.mean().idxmax()
        v_saa = boot_ratio(pm, None, saa, rng)
        v_str = boot_ratio(pm[:, :100], None, strong[best_name].to_numpy(), rng)
        v_ppo = boot_ratio(pm, ppo, None, rng)
        out.append(f"| {p} | {pm.shape[0]} | {pm.mean():,.0f} | {fmt(v_saa, pm.mean() / saa.mean() - 1)} | "
                   f"{fmt(v_str, pm[:, :100].mean() / strong[best_name].mean() - 1)} ({best_name}) | "
                   f"{fmt(v_ppo, pm.mean() / ppo.mean() - 1)} |")
    path = RES / "crn_algos" / "ppo_model" / "report.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
