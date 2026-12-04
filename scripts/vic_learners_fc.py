"""VIC under each learner in fixed-customer mode (advisor items R1.2 and A5.2).

For every algorithm with blind and lagged agents in HPC/results/crn_algos/<space>/<preset>/policies.csv (30 seeds,
200 test nights): VIC_A = mean(lagged) / mean(blind) - 1, seeds paired by index, two-level bootstrap; plus the
reference PPO (HPC/results/crn) and the both-tuned PPO pair (lagged-tuned lagged vs blind-tuned blind, independent
seeds). Also the learner-independent version: best lagged agent vs best blind agent among all learners, both maxima
re-selected in every bootstrap replicate (as scripts/vic_envelope.py, here in fixed-customer mode).
Output: HPC/results/algos/vic_learners_fc.csv and a table.
Usage : python scripts/vic_learners_fc.py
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
B = 2000


def agents(c: str) -> dict:
    out = {}
    p = pd.read_csv(RES / "crn" / c / "policies.csv")
    for reg in ("blind", "lagged"):
        out[("PPO", reg)] = p[(p.policy == "PPO") & (p.regime == reg)]
    for d in sorted((RES / "crn_algos").iterdir()):
        f = d / c / "policies.csv"
        if d.is_dir() and f.exists() and not d.name.endswith("_partial"):   # partial sets (16-29 seeds) must not replace the 30-seed ones
            q = pd.read_csv(f)
            for (pol, reg), g in q.groupby(["policy", "regime"]):
                if reg in ("blind", "lagged"):
                    out[(pol, reg)] = g
    return out


def main() -> int:
    rows = []
    for c in CELLS:
        ag = agents(c)
        nights = sorted(ag[("PPO", "lagged")].seed_id.unique())
        M = {k: g.drop_duplicates(["seed", "seed_id"]).pivot_table(index="seed", columns="seed_id",
                                                                     values="profit")[nights].to_numpy()
             for k, g in ag.items() if set(nights) <= set(g.seed_id)}
        rng = np.random.default_rng(zlib.crc32(("vfc" + c).encode()))
        n = len(nights)
        pairs = {a: (M[(a, "lagged")], M[(a, "blind")]) for a in {k[0] for k in M}
                 if (a, "lagged") in M and (a, "blind") in M}
        pairs["PPO tuned (both)"] = (M[("PPO-tuned", "lagged")], M[("PPO-tuned-blind", "blind")])
        for a, (L, Bl) in pairs.items():
            paired = a != "PPO tuned (both)" and len(L) == len(Bl)
            out = np.empty(B)
            for i in range(B):
                s = rng.integers(0, len(L), len(L))
                sb = s if paired else rng.integers(0, len(Bl), len(Bl))
                idx = rng.integers(0, n, n)
                out[i] = L[s][:, idx].mean() / Bl[sb][:, idx].mean() - 1
            rows.append({"preset": c, "learner": a, "vic": L.mean() / Bl.mean() - 1,
                         "lo": np.quantile(out, .025), "hi": np.quantile(out, .975),
                         "lagged": L.mean(), "blind": Bl.mean()})
        lagged = [v for k, v in M.items() if k[1] == "lagged"]
        blind = [v for k, v in M.items() if k[1] == "blind"]
        out = np.empty(B)
        for i in range(B):
            idx = rng.integers(0, n, n)
            bl = max(b[rng.integers(0, len(b), len(b))][:, idx].mean() for b in blind)
            la = max(x[rng.integers(0, len(x), len(x))][:, idx].mean() for x in lagged)
            out[i] = la / bl - 1
        est = max(x.mean() for x in lagged) / max(b.mean() for b in blind) - 1
        rows.append({"preset": c, "learner": "best of all (envelope)", "vic": est,
                     "lo": np.quantile(out, .025), "hi": np.quantile(out, .975)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "algos" / "vic_learners_fc.csv", index=False)
    t = df.assign(s=df.apply(lambda r: f"{100*r.vic:+.1f} [{100*r.lo:+.1f},{100*r.hi:+.1f}]", axis=1))
    print(t.pivot(index="learner", columns="preset", values="s")[CELLS].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
