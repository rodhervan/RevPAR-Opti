"""E4 (pre-registration §12): agent-vs-rivals outcomes with and without truncation
at the agent's sell-out. Mean per night over checkpoints and nights.

Usage: python scripts/compare_replay_truncation.py [v2_medium_R1 v2_medium_R0]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "data" / "results"


def summary(preset: str, suffix: str) -> pd.DataFrame:
    f = pd.read_csv(RES / f"agent_vs_rivals_final_{preset}{suffix}.csv")
    hot = f.groupby(["regime", "hotel"])[["profit", "occupancy"]].mean()
    mkt = f.groupby(["regime", "seed_ckpt", "night"])["profit"].sum().groupby("regime").mean()
    hot = hot.unstack("hotel")
    hot[("market", "total")] = mkt
    return hot


def main() -> int:
    presets = sys.argv[1:] or ["v2_medium_R1", "v2_medium_R0"]
    lines = []
    for p in presets:
        if not (RES / f"agent_vs_rivals_final_{p}_untrunc.csv").exists():
            continue
        t, u = summary(p, ""), summary(p, "_untrunc")
        lines += [f"## {p}", "", "| regime | hotel | profit trunc | profit untrunc | occ trunc | occ untrunc |",
                  "|---|---|---|---|---|---|"]
        order = [r for r in ("blind", "lagged", "full") if r in t.index]
        for r in order:
            for h in t["profit"].columns:
                lines.append(f"| {r} | {h} | {t.loc[r, ('profit', h)]:,.0f} | {u.loc[r, ('profit', h)]:,.0f} | "
                             f"{t.loc[r, ('occupancy', h)]:.3f} | {u.loc[r, ('occupancy', h)]:.3f} |")
            lines.append(f"| {r} | **market total** | {t.loc[r, ('market', 'total')]:,.0f} | "
                         f"{u.loc[r, ('market', 'total')]:,.0f} | | |")
        rank_t = list(t[("market", "total")].sort_values().index)
        rank_u = list(u[("market", "total")].sort_values().index)
        lines += ["", f"- market-total ranking, low to high: truncated {rank_t}; untruncated {rank_u}"
                      f" -> {'same' if rank_t == rank_u else 'CHANGED'}", ""]
    out = RES / "replay_truncation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
