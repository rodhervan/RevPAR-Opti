"""Tuning ablation (pre-registration §29, advisor item R2.3): tuned PPO (trial t02) with ONE setting put back to the
reference value, uninformed 100-room market, lagged regime, 30 seeds, standard-mode evaluation (best checkpoints,
test nights 70000-70199). Each ablated agent against tuned PPO and against the reference PPO: relative difference of
mean profit, 95% bootstrap interval and two-sided p-value as scripts/table6_holm.py (independent seeds, common
nights); Holm over the six comparisons with tuned PPO. A setting "matters" if putting it back loses at least 1% with
the interval below zero and a Holm p below 0.05.
Output: HPC/results/abl/ablation.csv and a markdown table.
Usage : python scripts/analyze_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_hpc30 import load_episodes  # noqa: E402
from table6_holm import holm, mat_std, test  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELL = "v2_medium_R0_kall"
ABL = {"lr": "learning rate 1e-4 (tuned 8e-4)", "ent": "entropy 0.005 (tuned 0.0005)",
       "batch": "batch 8,000, 150 iterations (tuned 16,000, 75)", "mb": "minibatch 512 (tuned 128)",
       "lam": "lambda 1.0 (tuned 0.95)", "vf": "shared value network (tuned separate)"}


def main() -> int:
    tuned = mat_std(load_episodes(RES / "algos" / "ppo", "best"), CELL)
    ref = mat_std(load_episodes(RES / "hpc30", "best"), CELL)
    rows = [{"setting": "tuned PPO", "seeds": len(tuned), "mean": tuned.mean()},
            {"setting": "reference PPO", "seeds": len(ref), "mean": ref.mean()}]
    r = rows[1]
    r["d_tuned"], r["lo_tuned"], r["hi_tuned"], r["p_tuned"] = test(ref, tuned, "abl|ref|tuned")
    for k, name in ABL.items():
        A = mat_std(load_episodes(RES / f"abl_{k}", "best"), CELL)
        r = {"setting": name, "seeds": len(A), "mean": A.mean()}
        r["d_tuned"], r["lo_tuned"], r["hi_tuned"], r["p_tuned"] = test(A, tuned, f"abl|{k}|tuned")
        r["d_ref"], r["lo_ref"], r["hi_ref"], r["p_ref"] = test(A, ref, f"abl|{k}|ref")
        rows.append(r)
    df = pd.DataFrame(rows)
    six = df.index[2:]
    df.loc[six, "p_holm"] = holm(df.loc[six, "p_tuned"].to_numpy())
    df["matters"] = (df["d_tuned"] <= -0.01) & (df["hi_tuned"] < 0) & (df["p_holm"] < 0.05)
    out = RES / "abl" / "ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    f = lambda r, s: ("" if pd.isna(r.get("d_" + s)) else  # noqa: E731
                      f"{100 * r['d_' + s]:+.1f}% [{100 * r['lo_' + s]:+.1f}, {100 * r['hi_' + s]:+.1f}]")
    print("| setting put back | seeds | mean profit | vs tuned PPO | Holm p | matters | vs reference PPO |")
    print("|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        hp = "" if pd.isna(r.get("p_holm")) else f"{r['p_holm']:.4f}"
        print(f"| {r['setting']} | {r['seeds']} | {r['mean']:,.0f} | {f(r, 'tuned')} | {hp} | "
              f"{'yes' if r['matters'] else ''} | {f(r, 'ref')} |")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
