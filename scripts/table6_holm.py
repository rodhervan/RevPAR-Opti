"""Table 6 with intervals and a multiple-comparison policy (advisor item R5.1-R5.2).

For each algorithm of the comparison (pre-registration §16) and each of the six markets, lagged regime: relative
difference of mean profit from the PPO reference, 95% bootstrap interval (each algorithm's seeds resampled
independently, then the common nights, as scripts/analyze_algos.py) and a two-sided bootstrap p-value
p = 2 min(P*(d <= 0), P*(d >= 0)). Holm's step-down procedure is applied over the 42 tests of the table
(family-wise error 5%). Verdicts:
  better = difference >= 1% and interval above 0 (the pre-registered rule), and also with Holm: Holm p < 0.05;
  worse  = interval below 0, and with Holm: Holm p < 0.05.
Standard mode (the pre-registered evaluation, HPC/results/algos/<space>/episodes vs HPC/results/hpc30) and, as a
check, fixed-customer mode (HPC/results/crn_algos/<space>/<preset>/policies.csv vs HPC/results/crn).
Output: HPC/results/algos/table6_holm.csv and a markdown table.
Usage : python scripts/table6_holm.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_hpc30 import load_episodes  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
SPACES = {"ppo_lstm": "PPO-LSTM", "ppo": "PPO-tuned", "sac": "SAC", "tqc": "TQC", "dqn": "DQN", "appo": "APPO",
          "impala": "IMPALA"}
B = 20000


def mat_std(eps: dict, preset: str) -> np.ndarray:
    keys = sorted(k for k in eps if k[:2] == (preset, "lagged"))
    nights = sorted(set.intersection(*(set(eps[k].index) for k in keys)))
    return np.vstack([eps[k].loc[nights].to_numpy() for k in keys])


def mat_fc(f: Path, policy: str) -> np.ndarray:
    p = pd.read_csv(f)
    g = p[(p.policy == policy) & (p.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
    return g.pivot_table(index="seed", columns="seed_id", values="profit").sort_index(axis=1).to_numpy()


def test(A: np.ndarray, R: np.ndarray, key: str) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    n = min(A.shape[1], R.shape[1])
    A, R = A[:, :n], R[:, :n]
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        a = A[rng.integers(0, len(A), len(A))][:, idx].mean()
        r = R[rng.integers(0, len(R), len(R))][:, idx].mean()
        d[i] = a / r - 1.0
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(A.mean() / R.mean() - 1.0), *map(float, np.quantile(d, [0.025, 0.975])), max(p, 1.0 / B)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def main() -> int:
    ref_std = load_episodes(RES / "hpc30", "best")
    rows = []
    for space, name in SPACES.items():
        eps = load_episodes(RES / "algos" / space, "best")
        fc_space = space
        for c in CELLS:
            r = {"algorithm": name, "preset": c}
            r["d"], r["lo"], r["hi"], r["p"] = test(mat_std(eps, c), mat_std(ref_std, c), f"std|{space}|{c}")
            f = RES / "crn_algos" / fc_space / c / "policies.csv"
            if f.exists():
                A = mat_fc(f, name)
                R = mat_fc(RES / "crn" / c / "policies.csv", "PPO")
                if A.size:
                    r["fc_d"], r["fc_lo"], r["fc_hi"], r["fc_p"] = test(A, R, f"fc|{space}|{c}")
            rows.append(r)
    df = pd.DataFrame(rows)
    for pre in ("", "fc_"):
        if pre + "p" not in df:
            continue
        ok = df[pre + "p"].notna()
        df.loc[ok, pre + "p_holm"] = holm(df.loc[ok, pre + "p"].to_numpy())
        better = (df[pre + "d"] >= 0.01) & (df[pre + "lo"] > 0)
        worse = df[pre + "hi"] < 0
        df[pre + "verdict"] = np.where(better, "better", np.where(worse, "worse", "-"))
        sig = df[pre + "p_holm"] < 0.05
        df[pre + "verdict_holm"] = np.where(better & sig, "better", np.where(worse & sig, "worse", "-"))
    out = RES / "algos" / "table6_holm.csv"
    df.to_csv(out, index=False)
    for pre, title in (("", "standard mode"), ("fc_", "fixed-customer mode")):
        print(f"\n## {title}\n")
        print("| market | " + " | ".join(SPACES.values()) + " |")
        print("|---|" + "---|" * len(SPACES))
        for c in CELLS:
            cells = []
            for name in SPACES.values():
                r = df[(df.algorithm == name) & (df.preset == c)].iloc[0]
                if pd.isna(r.get(pre + "d")):
                    cells.append("n/a"); continue
                mark = {"better": "▲", "worse": "▼", "-": ""}[r[pre + "verdict"]]
                hm = "" if r[pre + "verdict"] == r[pre + "verdict_holm"] else " (not after Holm)"
                cells.append(f"{100 * r[pre + 'd']:+.1f}% [{100 * r[pre + 'lo']:+.1f}, {100 * r[pre + 'hi']:+.1f}]"
                             f"{mark}{hm}")
            print(f"| {c} | " + " | ".join(cells) + " |")
        for name in SPACES.values():
            g = df[df.algorithm == name]
            print(f"{name}: better/worse {sum(g[pre + 'verdict'] == 'better')}/{sum(g[pre + 'verdict'] == 'worse')}, "
                  f"with Holm {sum(g[pre + 'verdict_holm'] == 'better')}/{sum(g[pre + 'verdict_holm'] == 'worse')}")
    print("saved", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
