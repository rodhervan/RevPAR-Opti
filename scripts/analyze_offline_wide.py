"""Offline learning from wider logs (pre-registration §29, addition of 2026-11-29, advisor item R6).

BC and CQL trained on the history written by equally informed DLP with manager deviations of sd 50 and 80 USD
(sd 20 is §16.7, scripts/analyze_offline.py), informed and uninformed 100-room markets, 30 seeds, final checkpoint,
fixed-customer nights 70000-70199. Each against its own behaviour policy on the test nights and against the
reference lagged PPO; bootstrap as analyze_offline.py (seeds, then nights, paired by night).
Output: HPC/results/crn_algos/offline_wide.csv
Usage : python scripts/analyze_offline_wide.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_offline import B, HIST, NIGHTS, RES, boot, seeded  # noqa: E402

CELLS = ["v2_medium_R1_kall", "v2_medium_R0_kall"]


def history(p: str, sd: int) -> np.ndarray:
    if sd == 20:
        d = pd.read_csv(RES / "crn_planning" / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        d = d[d.policy == HIST]
    else:
        d = pd.concat(pd.read_csv(f) for f in sorted((RES / "crn_planning" / p / "parts").glob(f"historial_sd{sd}_c*.csv")))
        assert d.policy.nunique() == 1, d.policy.unique()
    return d.drop_duplicates("seed_id").set_index("seed_id").profit.loc[NIGHTS].to_numpy()


def main() -> int:
    rng = np.random.default_rng(296)
    rows = []
    for p in CELLS:
        ppo = seeded(RES / "crn" / p / "policies.csv", "PPO")
        for sd in (20, 50, 80):
            tag = "" if sd == 20 else f"_sd{sd}"
            idx = rng.integers(0, len(NIGHTS), (B, len(NIGHTS)))
            h = history(p, sd)
            bm = {"PPO": boot(ppo, idx, rng), "history": boot(h, idx, rng)}
            for a in ("BC", "CQL"):
                x = seeded(RES / "crn_algos" / f"{a.lower()}{tag}" / p / "policies.csv", a)
                bx = boot(x, idx, rng)
                for ref in ("history", "PPO"):
                    r = bx / bm[ref] - 1
                    rows.append({"market": p, "sd": sd, "learner": a, "vs": ref, "mean": r.mean(),
                                 "lo": np.percentile(r, 2.5), "hi": np.percentile(r, 97.5), "seeds": x.shape[0],
                                 "profit": x.mean(), "history_profit": h.mean(), "ppo_profit": ppo.mean()})
    r = pd.DataFrame(rows)
    r.to_csv(RES / "crn_algos" / "offline_wide.csv", index=False)
    for (p, a), g in r.groupby(["market", "learner"], sort=False):
        for sd, s in g.groupby("sd"):
            s = s.set_index("vs")
            f = lambda x: f"{x['mean']:+.1%} [{x.lo:+.1%}, {x.hi:+.1%}]"  # noqa: E731
            print(f"{p} {a} sd{sd} ({int(s.seeds.iloc[0])} seeds): vs history {f(s.loc['history'])} | vs PPO {f(s.loc['PPO'])}"
                  f" | history {s.history_profit.iloc[0]:,.0f}  PPO {s.ppo_profit.iloc[0]:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
