"""30-seed capacity transfer (pre-registration §29, advisor item R5.4), fixed-customer mode.

Reads data/results/x1_hpc30/*.csv (scripts/cross_eval.py --ckpt-root checkpoints_hpc30 --capacity-only --crn): every
§14 agent (seeds 0-29; blind, lagged, full) in its own market and in the other two capacities of its roster. Transfer =
profit of the agents trained for another capacity relative to the target market's own agents (same regime), two-level
bootstrap as in scripts/analyze_x1.py (agents' seeds resampled independently, then the common nights).
Output: data/results/x1_hpc30_transfer.csv and a markdown summary.
Usage : python scripts/analyze_x1_hpc30.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_x1 import two_level  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "data" / "results"


def main() -> int:
    x = pd.concat(pd.read_csv(f) for f in sorted((RES / "x1_hpc30").glob("*.csv")))
    piv = x.pivot_table(index=["agent_preset", "regime", "seed", "target"], columns="seed_id", values="profit")
    rows = []
    for (tgt, reg), _ in x[x.agent_preset == x.target].groupby(["target", "regime"]):
        own = piv.xs((tgt, reg, tgt), level=("agent_preset", "regime", "target")).to_numpy()
        for src in sorted(set(x[(x.target == tgt) & (x.regime == reg)].agent_preset) - {tgt}):
            m = piv.xs((src, reg, tgt), level=("agent_preset", "regime", "target")).to_numpy()
            r, lo, hi = two_level(m, own, np.random.default_rng(zlib.crc32(f"{src}|{tgt}|{reg}".encode())))
            rows.append({"source": src, "target": tgt, "regime": reg, "seeds": len(m), "transfer": r, "lo": lo,
                         "hi": hi})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "x1_hpc30_transfer.csv", index=False)
    print(f"pairs {len(df)}: median transfer {df.transfer.median():+.1%}, worst {df.transfer.min():+.1%}, "
          f"best {df.transfer.max():+.1%}; interval below 0 in {(df.hi < 0).sum()}/{len(df)}")
    for reg, g in df.groupby("regime"):
        print(f"  {reg}: median {g.transfer.median():+.1%}, worst {g.transfer.min():+.1%} "
              f"({g.loc[g.transfer.idxmin(), 'source']} -> {g.loc[g.transfer.idxmin(), 'target']})")
    print(df.sort_values("transfer").head(6).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
