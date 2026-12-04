"""X1 (pre-registration §13): what a hotelier loses if the simulator is wrong.

Every trained agent (best checkpoint; k = 3 and k = all cells; blind and full) is
evaluated on the 200 evaluation nights in its own market and in the markets it was
not trained on: the other listing rule, the other capacities, and the other roster.
With --checkpoint final, the `final` checkpoints are evaluated in their own market
only. Idempotent: (agent run, checkpoint, target) pairs already stored are skipped.

Output: data/results/x1_cross_eval.csv  (agent, checkpoint, agent_preset, regime, seed,
        target, seed_id, profit)
Usage (WSL, needs ray): python scripts/cross_eval.py [--checkpoint best|final] [--nights 200]

30-seed capacity transfer (pre-registration §29, advisor item R5.4): the §14 agents of checkpoints_hpc30, own market
and the other two capacities only, one Slurm task per agent market and regime, each writing its own file:
  python scripts/cross_eval.py --ckpt-root checkpoints_hpc30 --capacity-only --crn --agent-preset v2_medium_R1_kall
      --regimes lagged --out data/results/x1_hpc30/v2_medium_R1_kall_lagged.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from revpar.market.benchmark import MarketRLPolicy
from revpar.market.config import PRESETS, get_preset
from revpar.market.grid import RUN_RE
from revpar.market.oracle import evaluate

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints_market"
OUT = REPO / "data" / "results" / "x1_cross_eval.csv"
TIGHT = ("loose", "medium", "tight")


def parse(preset: str):
    """v2_<tight>_<roster>[_kall] -> (tight, roster, kall) or None for other presets."""
    parts = preset.split("_")
    if len(parts) not in (3, 4) or parts[1] not in TIGHT or parts[2] not in ("R0", "R1"):
        return None
    if len(parts) == 4 and parts[3] != "kall":
        return None
    return parts[1], parts[2], len(parts) == 4


def name(tight, roster, kall):
    return f"v2_{tight}_{roster}" + ("_kall" if kall else "")


def targets(preset: str) -> list[str]:
    t, r, k = parse(preset)
    out = [preset, name(t, r, not k)]                                   # own, listing swap
    out += [name(t2, r, k) for t2 in TIGHT if t2 != t]                  # other capacities
    out.append(name(t, "R1" if r == "R0" else "R0", k))                 # other roster
    return [x for x in out if x in PRESETS]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="best", choices=["best", "final"])
    ap.add_argument("--nights", type=int, default=200)
    ap.add_argument("--ckpt-root", type=Path, default=CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--regimes", nargs="+", default=["blind", "full"])
    ap.add_argument("--agent-preset", help="only the agents trained in this market")
    ap.add_argument("--capacity-only", action="store_true", help="targets: own market and the other capacities")
    ap.add_argument("--crn", action="store_true", help="fixed-customer mode (market.crn = True)")
    args = ap.parse_args()
    CK = args.ckpt_root if args.ckpt_root.is_absolute() else REPO / args.ckpt_root
    OUTF = args.out if args.out.is_absolute() else REPO / args.out
    OUTF.parent.mkdir(parents=True, exist_ok=True)
    nights = [70_000 + i for i in range(args.nights)]
    done = pd.read_csv(OUTF) if OUTF.exists() else pd.DataFrame(columns=["agent", "checkpoint", "target"])
    have = set(zip(done["agent"], done["checkpoint"], done["target"]))
    rows = []
    for d in sorted(CK.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / args.checkpoint).exists() or not (d / "final").exists():
            continue
        preset, regime, seed = m.group(1), m.group(2), int(m.group(3) or 0)
        if regime not in args.regimes or parse(preset) is None:
            continue
        if args.agent_preset and preset != args.agent_preset:
            continue
        tgts = targets(preset) if args.checkpoint == "best" else [preset]
        if args.capacity_only:
            t0, r0, k0 = parse(preset)
            tgts = [x for x in tgts if parse(x)[1:] == (r0, k0)]
        todo = [t for t in tgts if (d.name, args.checkpoint, t) not in have]
        if not todo:
            continue
        pol = MarketRLPolicy(str(d / args.checkpoint))
        for tgt in todo:
            per: list[float] = []
            cfg = get_preset(tgt, information_regime=regime)
            if args.crn:
                cfg = replace(cfg, market=replace(cfg.market, crn=True))
            evaluate(cfg, pol, nights, collect=per)
            rows += [{"agent": d.name, "checkpoint": args.checkpoint, "agent_preset": preset,
                      "regime": regime, "seed": seed, "target": tgt, "seed_id": n, "profit": p}
                     for n, p in zip(nights, per)]
            print(f"{d.name:32s} [{args.checkpoint}] in {tgt:20s} {sum(per) / len(per):9,.0f}", flush=True)
        # write after every agent so the job is pausable
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(OUTF, index=False)
    print(f"saved -> {OUTF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
