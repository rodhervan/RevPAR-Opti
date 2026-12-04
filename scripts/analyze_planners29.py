"""Planner items of pre-registration §29 (advisor items O3.1-O3.2, O4.1-O4.3, O6, R1.3), fixed-customer mode.

Per market, on the 200 test nights:
  - the reference PPO (lagged) against equally informed DLP and its variants (top-weight price, draw from the mix,
    100 and 200 demand streams) and against SAA50-3p: mean(PPO) / mean(planner) - 1, bootstrap of PPO's training
    seeds and of the nights (planners are deterministic given the night);
  - each DLP variant against base DLP (bootstrap of nights);
  - blind planner (R1.3): blind PPO against blind DLP, and the planner's VIC = DLP (equally informed) / DLP (blind) - 1
    next to PPO's VIC_lagged;
  - share of days on which DLP's first-period price mix has more than one price (from the variants' logs).
Inputs: HPC/results/crn_planning/<preset>/policies.csv (merged), HPC/results/crn/<preset>/policies.csv
Output: HPC/results/crn_planning/planners29.csv and a markdown table.
Usage : python scripts/analyze_planners29.py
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
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall",
         "v2_medium_R1_kall_nb", "v2_loose_R1_kall_nb"]
DLP, SAA, BLIND = "DLP (justo)", "SAA50-3p (justo)", "DLP (ciego)"
VARIANTS = ["DLP-top (justo)", "DLP-draw (justo)", "DLP100 (justo)", "DLP200 (justo)"]
B = 4000


def boot(A: np.ndarray, Bv: np.ndarray, rng) -> tuple[float, float, float]:
    """mean(A) / mean(B) - 1; A seeds x nights (or 1 x nights), B 1 x nights; seeds then nights resampled."""
    n, out = A.shape[1], np.empty(B)
    for i in range(B):
        s = rng.integers(0, len(A), len(A))
        idx = rng.integers(0, n, n)
        out[i] = A[s][:, idx].mean() / Bv[:, idx].mean() - 1
    return float(A.mean() / Bv.mean() - 1), *np.quantile(out, [0.025, 0.975])


def fmt(t) -> str:
    return "n/a" if t is None else f"{100 * t[0]:+.1f}% [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


def main() -> int:
    rows = []
    for c in CELLS:
        f = RES / "crn_planning" / c / "policies.csv"
        if not f.exists():
            continue
        pl = pd.read_csv(f).drop_duplicates(["policy", "seed_id"])
        ag = pd.read_csv(RES / "crn" / c / "policies.csv").drop_duplicates(["policy", "regime", "seed", "seed_id"])
        nights = sorted(set(pl[pl.policy == DLP].seed_id) & set(ag.seed_id))
        rng = np.random.default_rng(zlib.crc32(c.encode()))

        def planner(name):
            g = pl[pl.policy == name].set_index("seed_id").profit
            return g.loc[nights].to_numpy()[None, :] if set(nights) <= set(g.index) else None

        def agent(regime):
            g = ag[(ag.policy == "PPO") & (ag.regime == regime)]
            return g.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy()

        lag, bl, base = agent("lagged"), agent("blind"), planner(DLP)
        r = {"preset": c, "nights": len(nights), "dlp_profit": base.mean()}
        for name in [DLP, SAA] + VARIANTS:
            P = planner(name)
            r[f"ppo_vs_{name}"] = boot(lag, P, rng) if P is not None else None
            if name in VARIANTS and P is not None:
                r[f"{name}_vs_dlp"] = boot(P, base, rng)
        Pb = planner(BLIND)
        if Pb is not None:
            r["blindppo_vs_blinddlp"] = boot(bl, Pb, rng)
            r["vic_planner"] = boot(base, Pb, rng)
        k = min(len(lag), len(bl))
        r["vic_ppo"] = boot(lag[:k], bl[:k].mean(0, keepdims=True), rng)   # point estimate as the paired version
        diag = pl[pl.policy.isin(VARIANTS[:2])]
        if "diag" in pl and diag["diag"].notna().any():
            d = [x for s in diag["diag"].dropna() for x in json.loads(s)]
            r["mix_share"] = float(np.mean([x[1] > 1 for x in d]))
            r["mix_share_first_day"] = float(np.mean([x[1] > 1 for x in d if x[0] == 30]))
        rows.append(r)
    out = RES / "crn_planning" / "planners29.csv"
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows]).to_csv(
        out, index=False)
    print("| market | PPO vs DLP | PPO vs SAA50-3p | PPO vs DLP-top | PPO vs DLP-draw | PPO vs DLP100 | PPO vs DLP200 | "
          "mixed days |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['preset']} | " + " | ".join(fmt(r.get(f"ppo_vs_{n}")) for n in [DLP, SAA] + VARIANTS)
              + f" | {100 * r.get('mix_share', float('nan')):.1f}% |")
    print("\n| market | DLP-top vs DLP | DLP-draw vs DLP | DLP100 vs DLP | DLP200 vs DLP |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['preset']} | " + " | ".join(fmt(r.get(f"{n}_vs_dlp")) for n in VARIANTS) + " |")
    print("\n| market | blind PPO vs blind DLP | VIC of DLP (equally informed vs blind) | VIC_lagged of PPO |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['preset']} | {fmt(r.get('blindppo_vs_blinddlp'))} | {fmt(r.get('vic_planner'))} | "
              f"{r['vic_ppo'][0] * 100:+.1f}% |")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
