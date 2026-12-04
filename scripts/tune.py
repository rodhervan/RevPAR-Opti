"""Hyperparameter search for the algorithm comparison (pre-registration §16).

Same protocol for every algorithm ("space"):
  stage 1  N_TRIALS random configurations (trial t00 = the current PPO settings), seed 0
  stage 2  the TOP_K best of stage 1 by validation profit, retrained with seeds 1-4
  pick     the configuration with the highest mean validation profit over seeds 0-4
Every trial gets the same budget of environment steps (STEP_BUDGET), is trained on the
tuning cell and is scored by its best checkpoint on the validation nights 90000-90199,
never on the test nights 70000-70199.

Subcommands:
  make   --space S           write HPC/cluster/tune/<S>_stage1.txt (one trial per line)
  eval   --space S --line L  validation profit of one trained trial -> HPC/results/tune/<S>/runs/
  stage2 --space S           write HPC/cluster/tune/<S>_stage2.txt from stage-1 results
  pick   --space S           print the ranking and the selected configuration
Trial line format: <trial> <seed> <preset> <regime> <train_market.py args...>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TRIAL_DIR = REPO / "HPC" / "cluster" / "tune"
RESULTS = Path(os.environ.get("REVPAR_TUNE_RESULTS", REPO / "HPC" / "results" / "tune"))
CELL = ("v2_medium_R1_kall", "lagged")
VAL_NIGHTS = [90_000 + i for i in range(200)]
STEP_BUDGET = 1_200_000          # = the 150 x 8000 steps of every PPO run so far
N_TRIALS, TOP_K, STAGE2_SEEDS = 40, 5, (1, 2, 3, 4)
DRAW_SEED = 20261019

# Current settings of every PPO run in §6-§15 (RLlib defaults where not set by train_market.py).
PPO_BASE = {"lr": 1e-4, "entropy": 0.005, "train-batch": 8000, "minibatch": 512, "epochs": 30,
            "clip": 0.3, "lam": 1.0, "hidden": "256,256", "vf-share": 1}


def _ppo(rng: np.random.Generator) -> dict:
    batch = int(rng.choice([4000, 8000, 16000]))
    return {"lr": float(np.exp(rng.uniform(np.log(3e-5), np.log(1e-3)))),
            "entropy": float(np.exp(rng.uniform(np.log(1e-4), np.log(3e-2)))),
            "train-batch": batch,
            "minibatch": int(rng.choice([m for m in (128, 256, 512, 1024) if m <= batch])),
            "epochs": int(rng.choice([5, 10, 20, 30])),
            "clip": float(rng.choice([0.1, 0.2, 0.3])),
            "lam": float(rng.choice([0.9, 0.95, 1.0])),
            "hidden": str(rng.choice(["64,64", "128,128", "256,256"])),
            "vf-share": int(rng.choice([0, 1]))}


def _ppo_lstm(rng: np.random.Generator) -> dict:
    return {**_ppo(rng), "lstm": True,
            "lstm-cell": int(rng.choice([32, 64, 128, 256])),
            "max-seq-len": int(rng.choice([10, 20, 30]))}


# SAC / TQC (§16.2-16.3). Every iteration samples >= 8,000 steps, so 150 iterations = 1.2M steps.
# One night (30 steps) per env runner per sampling round; the replay ratio (samples replayed
# per sample collected) is searched up to RLlib's default level (~64), which sets the run time.
SAC_BASE = {"algo": "sac", "iters": 150, "fragment": 30, "actor-lr": 3e-5, "critic-lr": 3e-4,
            "alpha-lr": 3e-4, "tau": 0.005, "initial-alpha": 1.0, "target-entropy": "auto",
            "train-batch": 256, "n-step": 1, "intensity": 64, "hidden": "256,256"}


def _loguniform(rng, lo, hi) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _sac(rng: np.random.Generator, algo: str = "sac") -> dict:
    return {"algo": algo, "iters": 150, "fragment": 30,
            "actor-lr": _loguniform(rng, 1e-5, 1e-3),
            "critic-lr": _loguniform(rng, 3e-5, 3e-3),
            "alpha-lr": _loguniform(rng, 3e-5, 3e-3),
            "tau": float(rng.choice([0.002, 0.005, 0.01, 0.02])),
            "initial-alpha": float(rng.choice([0.01, 0.1, 1.0])),
            "target-entropy": str(rng.choice(["auto", "-2"])),
            "train-batch": int(rng.choice([256, 512, 1024])),
            "n-step": int(rng.choice([1, 3])),
            "intensity": int(rng.choice([8, 16, 32, 64])),
            "hidden": str(rng.choice(["64,64", "128,128", "256,256"]))}


def _tqc(rng: np.random.Generator) -> dict:
    return {**_sac(rng, "tqc"), "n-critics": int(rng.choice([2, 3, 5])),
            "drop-quantiles": int(rng.choice([0, 2, 5]))}


def _dqn(rng: np.random.Generator) -> dict:
    return {"algo": "dqn", "iters": 150, "fragment": 30,
            "lr": _loguniform(rng, 3e-5, 1e-3),
            "train-batch": int(rng.choice([64, 256, 1024])),
            "intensity": int(rng.choice([8, 16, 32, 64])),
            "n-step": int(rng.choice([1, 3])),
            "dueling": int(rng.choice([0, 1])),
            "atoms": int(rng.choice([1, 51])),
            "target-freq": int(rng.choice([500, 2000, 8000])),
            "eps-steps": int(rng.choice([40_000, 120_000, 400_000])),
            "hidden": str(rng.choice(["64,64", "128,128", "256,256"]))}


# RLlib's DQN defaults, on the protocol's fragment, budget and replay-ratio ceiling.
DQN_BASE = {"algo": "dqn", "iters": 150, "fragment": 30, "lr": 5e-4, "train-batch": 32,
            "intensity": 64, "n-step": 1, "dueling": 1, "atoms": 1, "target-freq": 500,
            "eps-steps": 10_000, "eps-final": 0.05, "hidden": "256,256"}


# APPO / IMPALA (§16.6): iterations are time-based, so every trial stops at the 1.2M-step budget.
ASYNC_BASE = {"iters": 5000, "max-steps": STEP_BUDGET, "lr": 5e-4, "entropy": 0.01, "train-batch": 500,
              "vf-coef": 0.5, "grad-clip": 40.0, "hidden": "256,256", "vf-share": 1}


def _async(rng: np.random.Generator, algo: str) -> dict:
    hp = {"algo": algo, "iters": 5000, "max-steps": STEP_BUDGET,
          "lr": _loguniform(rng, 3e-5, 1e-3),
          "entropy": _loguniform(rng, 1e-4, 3e-2),
          "train-batch": int(rng.choice([500, 2000, 8000])),
          "vf-coef": float(rng.choice([0.25, 0.5, 1.0])),
          "grad-clip": float(rng.choice([10.0, 40.0, 100.0])),
          "hidden": str(rng.choice(["64,64", "128,128", "256,256"])),
          "vf-share": int(rng.choice([0, 1]))}
    if algo == "appo":
        hp.update(clip=float(rng.choice([0.2, 0.3, 0.4])), **{"cb-iters": int(rng.choice([1, 2, 4]))})
    return hp


SPACES = {
    # name: (sampler, trial t00)
    "ppo": (_ppo, PPO_BASE),
    "ppo_lstm": (_ppo_lstm, {**PPO_BASE, "lstm": True, "lstm-cell": 64, "max-seq-len": 30}),
    "sac": (_sac, SAC_BASE),
    "tqc": (_tqc, {**SAC_BASE, "algo": "tqc", "n-critics": 2, "drop-quantiles": 2}),
    "dqn": (_dqn, DQN_BASE),
    "appo": (lambda r: _async(r, "appo"), {"algo": "appo", **ASYNC_BASE, "clip": 0.4, "cb-iters": 2}),
    "impala": (lambda r: _async(r, "impala"), {"algo": "impala", **ASYNC_BASE}),
    # §29 (advisor item R2): the 40 PPO configurations of HPC/cluster/tune/ppo_stage1.txt scored in the BLIND
    # regime (stage-1 file copied with the regime changed, not re-drawn); stage 3 trains blind only.
    "ppo_blind": (_ppo, PPO_BASE),
}
SPACE_INDEX = {"ppo": 0, "ppo_lstm": 1, "sac": 2, "tqc": 3, "dqn": 4, "appo": 5, "impala": 6, "ppo_blind": 0}   # random stream of each space's draw
LOG_SCALE = ("lr", "entropy", "actor-lr", "critic-lr", "alpha-lr")


def to_args(hp: dict) -> str:
    hp = dict(hp)
    out = [f"--iters {hp.pop('iters', None) or math.ceil(STEP_BUDGET / hp['train-batch'])}"]
    for k, v in hp.items():
        if v is True:
            out.append(f"--{k}")
        else:
            out.append(f"--{k} {v:.3g}" if isinstance(v, float) and k in LOG_SCALE else f"--{k} {v}")
    return " ".join(out)


def read_lines(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def cmd_make(space: str) -> None:
    sampler, base = SPACES[space]
    rng = np.random.default_rng([DRAW_SEED, SPACE_INDEX[space]])
    trials = [base] + [sampler(rng) for _ in range(N_TRIALS - 1)]
    f = TRIAL_DIR / f"{space}_stage1.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# Stage 1 of the {space} search (pre-registration §16): {N_TRIALS} trials, seed 0.\n"
            f"# Drawn by scripts/tune.py make (draw seed {DRAW_SEED}); t00 = current settings.\n")
    body = "".join(f"t{i:02d} 0 {CELL[0]} {CELL[1]} {to_args(hp)}\n" for i, hp in enumerate(trials))
    with open(f, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(head + body)
    print(f"{f}: {len(trials)} trials")


def cmd_eval(space: str, line: list[str], ckpt_root: Path) -> None:
    from revpar.market.benchmark import MarketRLPolicy  # noqa: PLC0415
    from revpar.market.config import get_preset  # noqa: PLC0415
    from revpar.market.oracle import evaluate  # noqa: PLC0415

    trial, seed, preset, regime = line[:4]
    run = ckpt_root / "tune" / space / f"{trial}_s{seed}"
    out = RESULTS / space / "runs" / f"{trial}_s{seed}.csv"
    if out.exists():
        print(f"{out} exists; skipping"); return
    cfg = get_preset(preset, information_regime=regime)
    per: list[float] = []
    agg = evaluate(cfg, MarketRLPolicy(str(run / "best")), VAL_NIGHTS, collect=per)
    prog = pd.read_csv(run / "progress.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    pd.DataFrame({"trial": trial, "seed": int(seed), "seed_id": VAL_NIGHTS, "profit": per,
                  "train_best_usd": prog["best_usd"].iloc[-1],
                  "train_minutes": round(prog["seconds"].sum() / 60, 1)}).to_csv(tmp, index=False)
    os.replace(tmp, out)
    print(f"{trial} seed {seed}: validation profit {agg['profit_mean']:,.0f} (se {agg['profit_se']:,.0f})")


def results(space: str) -> pd.DataFrame:
    files = sorted((RESULTS / space / "runs").glob("*.csv"))
    if not files:
        sys.exit(f"no results under {RESULTS / space / 'runs'}")
    d = pd.concat(map(pd.read_csv, files))
    return (d.groupby(["trial", "seed"])
             .agg(profit=("profit", "mean"), train_minutes=("train_minutes", "first")).reset_index())


def cmd_stage2(space: str) -> None:
    r = results(space)
    s1 = r[r.seed == 0].sort_values("profit", ascending=False)
    n1 = len(read_lines(TRIAL_DIR / f"{space}_stage1.txt"))
    if len(s1) < n1:
        print(f"warning: only {len(s1)} of {n1} stage-1 trials have results")
    top = s1.head(TOP_K).trial.tolist()
    lines = {ln[0]: ln for ln in read_lines(TRIAL_DIR / f"{space}_stage1.txt")}
    f = TRIAL_DIR / f"{space}_stage2.txt"
    with open(f, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(f"# Stage 2 of the {space} search: top {TOP_K} of stage 1 by validation profit "
                 f"({', '.join(top)}), seeds {', '.join(map(str, STAGE2_SEEDS))}.\n")
        for t in top:
            for s in STAGE2_SEEDS:
                fh.write(" ".join([t, str(s)] + lines[t][2:]) + "\n")
    print(s1.head(TOP_K + 5).to_string(index=False))
    print(f"\n{f}: {TOP_K * len(STAGE2_SEEDS)} runs")


def cmd_pick(space: str) -> None:
    r = results(space)
    s1 = r[r.seed == 0].sort_values("profit", ascending=False).reset_index(drop=True)
    print(f"stage 1 ({len(s1)} trials, seed 0), validation profit per night:")
    print(s1.to_string())
    stage2 = TRIAL_DIR / f"{space}_stage2.txt"
    if not stage2.exists():
        return
    top = {ln[0] for ln in read_lines(stage2)}
    s2 = (r[r.trial.isin(top)].groupby("trial")
          .agg(seeds=("seed", "nunique"), profit=("profit", "mean"), sd=("profit", "std"))
          .sort_values("profit", ascending=False))
    print("\nstage 2 (seeds 0-4), mean validation profit per night:")
    print(s2.to_string())
    if (s2.seeds < 1 + len(STAGE2_SEEDS)).any():
        print("\nstage 2 incomplete; no selection yet")
        return
    best = s2.index[0]
    args = next(ln for ln in read_lines(TRIAL_DIR / f"{space}_stage1.txt") if ln[0] == best)[4:]
    print(f"\nselected: {best}\n  {' '.join(args)}")
    return best


STAGE3_CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
                "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]


def cmd_manifest(space: str, regimes: list[str]) -> None:
    """Stage 3: campaign manifest of the selected trial (6 base cells x regimes, seeds 0-29)."""
    best = cmd_pick(space)
    if best is None:
        sys.exit("no selection yet")
    a = next(ln for ln in read_lines(TRIAL_DIR / f"{space}_stage1.txt") if ln[0] == best)[4:]
    i = a.index("--iters")
    iters, args = a[i + 1], " ".join(a[:i] + a[i + 2:])
    n = 30 * len(STAGE3_CELLS) * len(regimes)
    lines = [f"# Stage 3 of the {space} search (pre-registration §16): selected trial {best}, seeds 0-29, {n} runs.",
             "#   <tier> <preset> <regime> <iters> <train_market.py args>"]
    lines += [f"S3 {c} {r} {iters} {args}" for r in regimes for c in STAGE3_CELLS]
    f = REPO / "HPC" / "cluster" / f"campaign_algo_{space}.txt"
    with open(f, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{f}: {len(lines) - 2} configurations")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval", "stage2", "pick", "manifest"])
    ap.add_argument("--regimes", default="lagged,blind", help="manifest: regimes of stage 3")
    ap.add_argument("--space", required=True, choices=sorted(SPACES))
    ap.add_argument("--line", help="eval: the trial line (as in the trial file)")
    ap.add_argument("--ckpt-root", default=os.environ.get("REVPAR_CKPT_ROOT", str(REPO / "checkpoints_tune")))
    a = ap.parse_args()
    if a.cmd == "make":
        cmd_make(a.space)
    elif a.cmd == "eval":
        cmd_eval(a.space, a.line.split(), Path(a.ckpt_root).expanduser())
    elif a.cmd == "stage2":
        cmd_stage2(a.space)
    elif a.cmd == "manifest":
        cmd_manifest(a.space, a.regimes.split(","))
    else:
        cmd_pick(a.space)
    return 0


if __name__ == "__main__":
    sys.exit(main())
