"""SAA50-3p as the main stochastic planner of the paper (advisor item O3.2): the statistics that the paper quotes for
equally informed SAA, recomputed for SAA50-3p from its logged paths (HPC/results/crn_planning/<preset>/policies.csv,
policy "SAA50-3p (justo)", fixed-customer test nights 70000-70199).

Per market: the logged path replayed on its night (exact: same customers, deterministic rivals) without a limit (check
against the logged profit), and with every price clipped to ±10% and ±20% of the posted price the day before (open
loop, as scripts/robustness_eval.py --block limit does for SAA with 20 futures); mean, VaR10 and CVaR10 per night;
mean absolute daily change (USD), share of daily changes above 20%, share of days at 500 USD.
Output: HPC/results/crn_planning/saa3p_main.csv and a table.
Usage : python scripts/saa3p_main.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
SAA = "SAA50-3p (justo)"


def one(args):
    from robustness_eval import Replay, market, play  # noqa: PLC0415
    preset, night, path = args
    cfg = market(preset)
    out = {"preset": preset, "seed_id": night}
    for key, lim in (("free", None), ("lim20", 0.20), ("lim10", 0.10)):
        prof, posted = play(cfg, Replay(path), night, limit=lim)
        out[key] = prof
        if key == "free":
            p = np.array(posted)
            dp = np.abs(np.diff(p)) if len(p) > 1 else np.array([0.0])
            rel = dp / np.maximum(p[:-1], 1.0) if len(p) > 1 else np.array([0.0])
            out.update(mean_abs_change=float(dp.mean()), share_change_gt20=float(np.mean(rel > 0.20)),
                       at_max=float(np.mean(p >= 499.5)), days=len(p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tasks, logged = [], {}
    for c in CELLS:
        pl = pd.read_csv(RES / "crn_planning" / c / "policies.csv", usecols=["policy", "seed_id", "profit", "path"])
        g = pl[pl.policy == SAA].drop_duplicates("seed_id")
        for n, p, pr in zip(g.seed_id, g.path, g.profit):
            tasks.append((c, int(n), json.loads(p)))
            logged[(c, int(n))] = pr
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, tasks, chunksize=4))
    df = pd.DataFrame(rows)
    df["logged"] = [logged[(c, n)] for c, n in zip(df.preset, df.seed_id)]
    out = RES / "crn_planning" / "saa3p_main.csv"
    df.to_csv(out, index=False)
    print("| market | nights | max replay error | mean | VaR10 | CVaR10 | daily change USD | changes >20% | days at 500 | "
          "±20% | ±10% |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CELLS:
        g = df[df.preset == c]
        v = np.sort(g.free.to_numpy())
        print(f"| {c} | {len(g)} | {np.abs(g.free - g.logged).max():.2f} | {v.mean():,.0f} | {np.quantile(v, 0.1):,.0f} | "
              f"{v[:max(1, len(v) // 10)].mean():,.0f} | {g.mean_abs_change.mean():.1f} | {100 * g.share_change_gt20.mean():.1f}% | "
              f"{100 * g.at_max.mean():.1f}% | {100 * (g.lim20.mean() / g.free.mean() - 1):+.1f}% | "
              f"{100 * (g.lim10.mean() / g.free.mean() - 1):+.1f}% |")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
