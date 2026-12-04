"""Fixed-customer VIC and gain over the best fixed price per market (pre-registrations §26 and §29).

For each market found in HPC/results/crn/<preset>/policies.csv (agents label PPO, blind and lagged regimes):
  VIC_lagged = mean(lagged) / mean(blind) - 1, seeds paired by index, two-level bootstrap (seeds, then nights);
  gain = mean(lagged) / best fixed price - 1, same bootstrap (the rule is one deterministic policy);
  ceiling = share of the lagged agent's posted prices at the 500 USD ceiling (from the price paths);
  VIC_full = mean(full) / mean(blind) - 1 as VIC_lagged, where the full regime was run.
Outputs HPC/results/sens/fixed_customer.csv and prints a markdown table.
Usage : python scripts/analyze_sens.py PRESET [PRESET ...]
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CRN = REPO / "HPC" / "results" / "crn"
OUT = REPO / "HPC" / "results" / "sens" / "fixed_customer.csv"
B = 2000
P_MAX = 500.0


def matrix(pol: pd.DataFrame, policy: str, regime: str, nights, seeds=None) -> np.ndarray | None:
    g = pol[(pol["policy"] == policy) & (pol["regime"] == regime)]
    if g.empty:
        return None
    if seeds is not None:                                       # pair regimes on their common training seeds
        g = g[g["seed"].isin(seeds)]
    return g.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy()


def ratio_ci(A: np.ndarray, Bm: np.ndarray, rng, paired: bool) -> tuple[float, float, float]:
    """mean(A)/mean(B) - 1; A, B seeds x nights (B may have one row); seeds paired by row when paired."""
    n = A.shape[1]
    est = A.mean() / Bm.mean() - 1
    out = np.empty(B)
    for i in range(B):
        s = rng.integers(0, len(A), len(A))
        idx = rng.integers(0, n, n)
        b = Bm[s] if paired else Bm[rng.integers(0, len(Bm), len(Bm))]
        out[i] = A[s][:, idx].mean() / b[:, idx].mean() - 1
    lo, hi = np.quantile(out, [0.025, 0.975])
    return est, lo, hi


def analyse(preset: str) -> dict:
    pol = pd.read_csv(CRN / preset / "policies.csv")
    pol = pol.drop_duplicates(["policy", "regime", "seed", "seed_id"])
    nights = sorted(pol["seed_id"].unique())
    rng = np.random.default_rng(zlib.crc32(preset.encode()))
    ppo = pol[pol["policy"] == "PPO"]
    common = set(ppo[ppo["regime"] == "lagged"]["seed"]) & set(ppo[ppo["regime"] == "blind"]["seed"])
    lag, bl = matrix(pol, "PPO", "lagged", nights, common), matrix(pol, "PPO", "blind", nights, common)
    fixed = [p for p in pol["policy"].unique() if p.startswith("Fixed best")]
    row = {"preset": preset, "nights": len(nights)}
    if lag is not None and bl is not None:
        k = min(len(lag), len(bl))
        row.update(zip(("vic", "vic_lo", "vic_hi"), ratio_ci(lag[:k], bl[:k], rng, paired=True)))
        row["seeds"] = k
        row["material"] = bool(row["vic"] >= 0.03 and row["vic_lo"] > 0)
        row["lagged"], row["blind"] = lag.mean(), bl.mean()
    full = matrix(pol, "PPO", "full", nights)
    if full is not None and bl is not None:                     # §29 O1.1: VIC_full where the full regime ran
        k = min(len(full), len(bl))
        row.update(zip(("vic_full", "vic_full_lo", "vic_full_hi"), ratio_ci(full[:k], bl[:k], rng, paired=True)))
    if fixed and lag is not None:
        F = matrix(pol, fixed[0], "rule", nights)
        row["best_fixed"] = fixed[0]
        row["fixed_profit"] = F.mean()
        row.update(zip(("gain", "gain_lo", "gain_hi"), ratio_ci(lag, F, rng, paired=False)))
    if lag is not None:
        paths = pol[(pol["policy"] == "PPO") & (pol["regime"] == "lagged")]["path"]
        prices = np.concatenate([np.asarray(json.loads(p), dtype=float).ravel() for p in paths])
        row["ceiling_share"] = float(np.mean(prices >= P_MAX - 0.5))
    return row


def main() -> int:
    rows = [analyse(p) for p in sys.argv[1:]]
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        old = pd.read_csv(OUT)
        df = pd.concat([old[~old["preset"].isin(df["preset"])], df], ignore_index=True)
    df.to_csv(OUT, index=False)
    pct = lambda r, k: f"{100 * r[k]:+.1f}% [{100 * r[k + '_lo']:+.1f}, {100 * r[k + '_hi']:+.1f}]"
    print("| market | seeds | VIC_lagged | material | gain over best fixed | best fixed | at 500 USD |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['preset']} | {r.get('seeds', '')} | {pct(r, 'vic') if 'vic' in r else ''} | "
              f"{'yes' if r.get('material') else 'no'} | {pct(r, 'gain') if 'gain' in r else ''} | "
              f"{r.get('best_fixed', '')} | {100 * r.get('ceiling_share', float('nan')):.1f}% |"
              + (f" VIC_full {pct(r, 'vic_full')}" if "vic_full" in r else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
