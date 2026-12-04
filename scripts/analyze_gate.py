"""Operating-envelope gate (pre-registration §24) and the §22-amendment levels: readings as pre-registered.

Gated PPO (seeds 0-29 since §29 R5.4) against the agent alone (same seeds), fair DLP and the best fixed price (hindsight per
scenario) on the same fixed-customer test nights. Agent alone, DLP and the fixed grid come from crn/ and
crn_planning/ (base), the §18.2 level block (m0.5, m2.0, surge) and the level_ext block (m0.35, m2.8).
Output: HPC/results/robustness/report_gate.md
Usage : python scripts/analyze_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_robustness import CELLS, NIGHTS, RES, ROB, SHORT, best_fixed, block, mat, pick  # noqa: E402

SCEN = ["base", "m0.35", "m0.5", "m2.0", "m2.8", "surge"]
SRC = {"m0.5": "level", "m2.0": "level", "surge": "level", "m0.35": "level_ext", "m2.8": "level_ext"}
B = 2000
DLP = "DLP (justo)"


def seeds_rows(d: pd.DataFrame, seeds) -> np.ndarray:
    d = d[d.seed.isin(seeds) & d.seed_id.isin(NIGHTS)]
    return d.pivot_table(index="seed", columns="seed_id", values="profit").loc[sorted(seeds), NIGHTS].to_numpy()


def others(p: str, scen: str, seeds) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if scen == "base":
        c = pd.read_csv(RES / "crn" / p / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        ag = seeds_rows(c[(c.policy == "PPO") & (c.regime == "lagged")], seeds)
        pl = pd.read_csv(RES / "crn_planning" / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        dl = mat(pl[(pl.policy == DLP) & pl.seed_id.isin(NIGHTS)].assign(seed=0))
        name, fx = best_fixed(block("level", p), "base")
    else:
        d = block(SRC[scen], p)
        ag = seeds_rows(d[(d.policy == "PPO") & (d.scenario == scen)], seeds)
        dl = pick(d, DLP, scen)
        name, fx = best_fixed(d, scen)
    return ag, dl, fx, name


def ratio_ci(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    """mean(a)/mean(b) - 1; a is seeds x nights; b is seeds x nights or 1 x nights (paired by night)."""
    s, n = a.shape
    vals = []
    for _ in range(B):
        i, j = rng.integers(0, s, s), rng.integers(0, n, n)
        bb = b[np.ix_(i, j)] if b.shape[0] == s else b[:, j]
        vals.append(a[np.ix_(i, j)].mean() / bb.mean() - 1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return a.mean() / b.mean() - 1, lo, hi


def f(e) -> str:
    star = "" if e[1] <= 0 <= e[2] else (" ▲" if e[1] > 0 else " ▼")
    return f"{e[0]:+.1%} [{e[1]:+.1%}, {e[2]:+.1%}]{star}"


def main() -> int:
    rng = np.random.default_rng(24)
    out = ["# §24 Operating-envelope gate (exploratory) and the §22 amendment levels", "",
           "Gated = §14 lagged PPO until its bookings on hand leave the 1-99% band of its validation nights, then fair DLP. "
           "Seeds 0-29 (0-9 until 2026-11-24; §29 R5.4), test nights 70000-70199, fixed-customer mode. ▲/▼ = 95% interval above/below 0.", ""]
    out += ["| market | scenario | gate trips | gated vs agent alone | gated vs fair DLP | agent vs fair DLP | "
            "gated vs best fixed | agent vs best fixed |", "|---|---|---|---|---|---|---|---|"]
    tally = {}
    for p in CELLS:
        g = pd.read_csv(ROB / "gate" / f"{p}.csv")
        seeds = sorted(g.seed.unique())
        for sc in SCEN:
            gs = g[g.scenario == sc]
            gm = seeds_rows(gs, seeds)
            ag, dl, fx, _ = others(p, sc, seeds)
            trips = (gs.switch_day >= 0).mean()
            e_ga, e_gd, e_ad = ratio_ci(gm, ag, rng), ratio_ci(gm, dl, rng), ratio_ci(ag, dl, rng)
            e_gf, e_af = ratio_ci(gm, fx, rng), ratio_ci(ag, fx, rng)
            out.append(f"| {SHORT[p]} | {sc} | {trips:.0%} | {f(e_ga)} | {f(e_gd)} | {f(e_ad)} | {f(e_gf)} | {f(e_af)} |")
            tally[(p, sc)] = (e_ga, trips)
    base_ok = sum(tally[(p, "base")][0][0] > -0.005 for p in CELLS)
    low_ok = sum(tally[(p, "m0.5")][0][1] > 0 for p in CELLS)
    out += ["", "## Pre-registered reading", "",
            f"- Cost on base nights under 0.5%: {base_ok} of 6 markets (needs ≥ 4).",
            f"- Gated above the agent alone at m = 0.5 (interval excluding 0): {low_ok} of 6 markets (needs ≥ 4).",
            f"- **The gate {'works' if base_ok >= 4 and low_ok >= 4 else 'does not meet the pre-registered bar'}.**", ""]
    (ROB / "report_gate.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
