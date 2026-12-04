"""Offline learning from the hotel's own history (pre-registration §16.7): BC and CQL.

On the fixed-customer nights 70000-70199 of the 6 base markets, relative profit per night of
BC and CQL (30 seeds each, final checkpoint) against
  - the behaviour policy that wrote the history ("DLP con desvíos (historial)"),
  - fair DLP (§17.1),
  - §14 lagged PPO (30 seeds).
Bootstrap: over seeds (each seeded policy separately), then nights, paired by night.
Reading (§16.7, per market, then a count over the 6):
  - improves on the hotel's practice: above the behaviour policy by >= 1% with the 95% interval
    excluding 0;
  - matches simulator-trained RL: CQL at or above PPO (interval not below 0) in >= 4 of 6 markets.
Output: HPC/results/crn_algos/offline_report.md
Usage : python scripts/analyze_offline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
NIGHTS = list(range(70_000, 70_200))
HIST = "DLP con desvíos (historial)"
B = 4000


def seeded(f: Path, policy: str) -> np.ndarray:
    d = pd.read_csv(f, usecols=["policy", "regime", "seed", "seed_id", "profit"])
    d = d[(d.policy == policy) & (d.regime == "lagged") & d.seed_id.isin(NIGHTS)]
    return d.pivot_table(index="seed", columns="seed_id", values="profit")[NIGHTS].to_numpy()  # seeds x nights


def boot(x: np.ndarray, idx: np.ndarray, rng) -> np.ndarray:
    """Bootstrap means: x is seeds x nights (resample seeds, then the shared night draw) or nights."""
    if x.ndim == 1:
        return x[idx].mean(1)
    si = rng.integers(0, x.shape[0], (len(idx), x.shape[0]))
    return np.array([x[s][:, i].mean() for s, i in zip(si, idx)])


def main() -> int:
    rng = np.random.default_rng(167)
    rows, out = [], ["# Offline learning from the hotel's history (pre-registration §16.7)", "",
                     "Fixed-customer nights 70000-70199; relative profit per night, 95% bootstrap interval "
                     "(seeds, then nights; paired by night). BC and CQL: 30 seeds, final checkpoint, no tuning.", ""]
    for p in CELLS:
        pl = pd.read_csv(RES / "crn_planning" / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        pl = pl[pl.seed_id.isin(NIGHTS)].pivot_table(index="seed_id", columns="policy", values="profit").loc[NIGHTS]
        pol = {"BC": seeded(RES / "crn_algos" / "bc" / p / "policies.csv", "BC"),
               "CQL": seeded(RES / "crn_algos" / "cql" / p / "policies.csv", "CQL"),
               "PPO": seeded(RES / "crn" / p / "policies.csv", "PPO"),
               "history": pl[HIST].to_numpy(), "fair DLP": pl["DLP (justo)"].to_numpy()}
        idx = rng.integers(0, len(NIGHTS), (B, len(NIGHTS)))
        bm = {k: boot(v, idx, rng) for k, v in pol.items()}
        for a in ["BC", "CQL"]:
            for ref in ["history", "fair DLP", "PPO"]:
                r = bm[a] / bm[ref] - 1
                lo, hi = np.percentile(r, [2.5, 97.5])
                rows.append({"market": p, "learner": a, "vs": ref, "mean": r.mean(), "lo": lo, "hi": hi,
                             "seeds": pol[a].shape[0]})
        out.append(f"- {p}: profit/night history {pol['history'].mean():,.0f}, fair DLP {pol['fair DLP'].mean():,.0f}, "
                   f"BC {pol['BC'].mean():,.0f}, CQL {pol['CQL'].mean():,.0f}, PPO {pol['PPO'].mean():,.0f}")
    r = pd.DataFrame(rows)
    out += ["", "| market | learner | vs history | vs fair DLP | vs PPO |", "|---|---|---|---|---|"]
    fmt = lambda x: f"{x['mean']:+.2%} [{x.lo:+.2%}, {x.hi:+.2%}]"  # noqa: E731
    for (p, a), g in r.groupby(["market", "learner"], sort=False):
        g = g.set_index("vs")
        out.append(f"| {p} | {a} | {fmt(g.loc['history'])} | {fmt(g.loc['fair DLP'])} | {fmt(g.loc['PPO'])} |")
    h = r[r.vs == "history"]
    imp = h[(h["mean"] >= 0.01) & (h.lo > 0)]
    cql_ppo = r[(r.learner == "CQL") & (r.vs == "PPO")]
    match = int((cql_ppo.hi >= 0).sum())
    out += ["", "## Reading (§16.7)", "",
            f"- Improves on the hotel's practice (>= 1% above the history, interval excluding 0): "
            f"BC in {int((imp.learner == 'BC').sum())}/6, CQL in {int((imp.learner == 'CQL').sum())}/6 markets.",
            f"- CQL at or above PPO (interval not below 0): {match}/6 markets -> "
            + ("matches simulator-trained RL (>= 4 of 6)." if match >= 4 else
               "does not match simulator-trained RL; training in a simulator adds the difference to PPO.")]
    path = RES / "crn_algos" / "offline_report.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    r.to_csv(RES / "crn_algos" / "offline_summary.csv", index=False)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
