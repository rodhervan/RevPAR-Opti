"""Depth of the readable rules (pre-registration §20, exploratory).

Share of the agent's gain over the best fixed price kept by trees of depth 2-8, on the test nights:
share = (tree - best fixed) / (agent - best fixed), best fixed with hindsight (as §18.4), bootstrap over
nights. Reuses the helpers of scripts/analyze_robustness.py.
Output: HPC/results/robustness/report_trees_depth.md and trees_depth_summary.csv.
Usage : python scripts/analyze_trees_depth.py [--sub trees_full]   (§23: trees on the full observation)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from analyze_robustness import B, CELLS, NIGHTS, ROB, SHORT, best_fixed, block, boot, mat, ref  # noqa: E402

DEPTHS = [2, 3, 4, 5, 6, 8]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="trees_depth", choices=["trees_depth", "trees_full"])
    sub = ap.parse_args().sub
    rng = np.random.default_rng(20)
    rows, out = [], [f"# {'§23 Trees on the full observation' if sub == 'trees_full' else '§20 Depth of the readable rules'} (exploratory)", "",
                     "Share of the agent's gain over the best fixed price kept by a tree of each depth, on the "
                     "test nights 70000-70199 [95% CI, night bootstrap]. Leaves in brackets. Readable depth = "
                     "smallest depth with share >= 90%.", ""]
    hdr = "| market | agent | " + " | ".join(f"d{d}" for d in DEPTHS) + " | readable depth |"
    out += [hdr, "|" + "---|" * (len(DEPTHS) + 3)]
    for p in CELLS:
        t = pd.read_csv(ROB / sub / f"{p}.csv")
        info = json.loads((ROB / sub / f"{p}_trees.json").read_text(encoding="utf-8"))
        _name, fx = best_fixed(block("level", p), "base")
        for agent in ["PPO", "PPO-tuned"]:
            ag = ref(p, agent)
            idx = rng.integers(0, len(NIGHTS), (B, len(NIGHTS)))
            fb, ab = boot(fx, idx), boot(ag, idx)
            cells, readable = [], None
            for d in DEPTHS:
                tr = mat(t[t.policy == f"Árbol d{d} {agent}"])
                est = (tr.mean() - fx.mean()) / (ag.mean() - fx.mean())
                lo, hi = np.percentile((boot(tr, idx) - fb) / (ab - fb), [2.5, 97.5])
                leaves = info[f"d{d} {agent}"]["leaves"]
                r2 = info[f"d{d} {agent}"]["r2_valid"]
                cells.append(f"{est:.0%} [{lo:.0%}, {hi:.0%}] ({leaves})")
                if readable is None and est >= 0.9:
                    readable = d
                rows.append({"market": p, "agent": agent, "depth": d, "leaves": leaves, "r2_valid": r2,
                             "tree": tr.mean(), "agent_profit": ag.mean(), "best_fixed": fx.mean(),
                             "share": est, "lo": lo, "hi": hi})
            out.append(f"| {SHORT[p]} | {agent} | " + " | ".join(cells) + f" | {readable or 'none ≤ 8'} |")
    out.append("")
    (ROB / f"report_{sub}.md").write_text("\n".join(out), encoding="utf-8")
    pd.DataFrame(rows).to_csv(ROB / f"{sub}_summary.csv", index=False)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
