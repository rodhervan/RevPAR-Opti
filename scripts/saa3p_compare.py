"""Comparisons against SAA50-3p, the main stochastic planner of the paper (advisor item O3.2), fixed-customer mode,
test nights 70000-70199: reference PPO (lagged), tuned PPO (lagged) and the matched-model PPO of the asymmetry control
against equally informed SAA50-3p; SAA50-3p's share of the clairvoyant reference (HPC/results/crn/summary.csv).
Bootstrap as scripts/analyze_planners29.py (agent seeds, then nights; the planner is deterministic given the night).
Output: HPC/results/crn_planning/saa3p_compare.csv and a table.
Usage : python scripts/saa3p_compare.py
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
SAA, DLP = "SAA50-3p (justo)", "DLP (justo)"
B = 4000


def boot(A: np.ndarray, P: np.ndarray, rng) -> tuple[float, float, float]:
    n, out = A.shape[1], np.empty(B)
    for i in range(B):
        s = rng.integers(0, len(A), len(A))
        idx = rng.integers(0, n, n)
        out[i] = A[s][:, idx].mean() / P[:, idx].mean() - 1
    return float(A.mean() / P.mean() - 1), *map(float, np.quantile(out, [0.025, 0.975]))


def agent(f: Path, policy: str, nights: list[int]) -> np.ndarray | None:
    if not f.exists():
        return None
    g = pd.read_csv(f, usecols=["policy", "regime", "seed", "seed_id", "profit"])
    g = g[(g.policy == policy) & (g.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
    if g.empty:
        return None
    return g.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy()


def main() -> int:
    summ = pd.read_csv(RES / "crn" / "summary.csv")
    rows = []
    for c in CELLS:
        pl = pd.read_csv(RES / "crn_planning" / c / "policies.csv").drop_duplicates(["policy", "seed_id"])
        nights = sorted(pl[pl.policy == SAA].seed_id)
        P = pl[pl.policy == SAA].set_index("seed_id").profit.loc[nights].to_numpy()[None, :]
        Pd = pl[pl.policy == DLP].set_index("seed_id").profit.loc[nights].to_numpy()[None, :]
        rng = np.random.default_rng(zlib.crc32(("s3p" + c).encode()))
        orc = pd.read_csv(RES / "crn" / c / "oracle.csv").drop_duplicates("seed_id").set_index("seed_id").profit
        r = {"preset": c, "nights": len(nights), "saa3p_mean": float(P.mean()),
             "saa3p_share": float(P.mean() / orc.loc[nights].mean()),
             "saa3p_share_all": float(P.mean() / summ[(summ.preset == c) & (summ.policy == "clarividente")]["mean"].iloc[0]),
             "dlp_vs_saa3p": float(Pd.mean() / P.mean() - 1)}
        for key, f, pol in (("ppo", RES / "crn" / c / "policies.csv", "PPO"),
                            ("ppo_tuned", RES / "crn_algos" / "ppo" / c / "policies.csv", "PPO-tuned"),
                            ("ppo_lstm", RES / "crn_algos" / "ppo_lstm" / c / "policies.csv", "PPO-LSTM"),
                            ("ppo_model", RES / "crn_algos" / "ppo_model" / c / "policies.csv", "PPO-modelo")):
            A = agent(f, pol, nights)
            if A is not None:
                r[key] = boot(A, P, rng)
        rows.append(r)
    out = RES / "crn_planning" / "saa3p_compare.csv"
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows]).to_csv(
        out, index=False)
    f = lambda t: "n/a" if t is None else f"{100 * t[0]:+.1f}% [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"  # noqa: E731
    print("| market | nights | SAA50-3p / clairvoyant | DLP vs SAA50-3p | PPO ref | PPO tuned | PPO-LSTM | matched-model PPO |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['preset']} | {r['nights']} | {100 * r['saa3p_share']:.1f}% ({100 * r['saa3p_share_all']:.1f}%) | "
              f"{100 * r['dlp_vs_saa3p']:+.1f}% | {f(r.get('ppo'))} | {f(r.get('ppo_tuned'))} | {f(r.get('ppo_lstm'))} | "
              f"{f(r.get('ppo_model'))} |")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
