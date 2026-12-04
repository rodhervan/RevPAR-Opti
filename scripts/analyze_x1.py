"""X1 analysis (pre-registration §13): what a hotelier loses if the simulator is wrong.

transfer ratio = mean profit of agents trained in market S and run in market T
                 / mean profit of T's own agents (same regime) - 1
Two-level bootstrap: training seeds of the source agents and of T's own agents are
resampled independently, then the 200 nights (same nights for both). Also the
transferred agents against T's best fixed price and pace rule (per-night profits from
the grid / exploratory episode files). Robust = keeps >= 95% of T's own agents' profit
and beats T's best fixed price and pace rule (intervals exclude 0).

Input : data/results/x1_cross_eval.csv, v2_episodes*/ (baselines)
Output: data/results/x1_transfer.md, data/results/x1_transfer.csv
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "data" / "results"
B = 4000


def kind(src: str, tgt: str) -> str:
    s, t = src.split("_"), tgt.split("_")
    if s[1:3] == t[1:3]:
        return "listing rule"
    if s[2] != t[2]:
        return "rival group"
    return "capacity"


def baselines(target: str) -> pd.DataFrame | None:
    """Per-night profit of the best fixed price and the pace rule in the target market."""
    for d in ("v2_episodes", "v2_episodes_explore"):
        f = RES / d / f"{target}_blind.csv"
        if f.exists():
            df = pd.read_csv(f).set_index("seed_id")
            fixed = [c for c in df.columns if c.startswith("Fixed best")]
            if fixed and "Pace rule" in df.columns:
                return df[[fixed[0], "Pace rule"]].rename(columns={fixed[0]: "fixed", "Pace rule": "pace"})
    return None


def two_level(src: np.ndarray, ref: np.ndarray, rng, independent_ref: bool = True) -> tuple:
    """src: seeds x nights; ref: seeds x nights (or 1 x nights for a baseline)."""
    n = src.shape[1]
    out = np.empty(B)
    for i in range(B):
        a = src[rng.integers(0, len(src), len(src))]
        b = ref[rng.integers(0, len(ref), len(ref))] if independent_ref else ref
        idx = rng.integers(0, n, n)
        out[i] = a[:, idx].mean() / b[:, idx].mean() - 1.0
    return float(src.mean() / ref.mean() - 1.0), *np.quantile(out, [0.025, 0.975])


def main() -> int:
    x = pd.read_csv(RES / "x1_cross_eval.csv")
    best = x[x["checkpoint"] == "best"]
    piv = best.pivot_table(index=["agent_preset", "regime", "seed", "target"], columns="seed_id", values="profit")
    rows = []
    for (tgt, reg), _ in best[best["agent_preset"] == best["target"]].groupby(["target", "regime"]):
        own = piv.xs((tgt, reg, tgt), level=("agent_preset", "regime", "target")).to_numpy()
        base = baselines(tgt)
        for src in sorted(set(best[(best["target"] == tgt) & (best["regime"] == reg)]["agent_preset"]) - {tgt}):
            m = piv.xs((src, reg, tgt), level=("agent_preset", "regime", "target")).to_numpy()
            rng = np.random.default_rng(zlib.crc32(f"{src}|{tgt}|{reg}".encode()))
            r, lo, hi = two_level(m, own, rng)
            row = {"source": src, "target": tgt, "kind": kind(src, tgt), "regime": reg,
                   "seeds": len(m), "transfer": r, "lo": lo, "hi": hi}
            if base is not None:
                nights = piv.columns
                for b in ("fixed", "pace"):
                    ref = base.loc[nights, b].to_numpy()[None, :]
                    v, l2, h2 = two_level(m, ref, rng, independent_ref=False)
                    row.update({f"vs_{b}": v, f"vs_{b}_lo": l2, f"vs_{b}_hi": h2})
            row["robust"] = bool(row["lo"] > -0.05 and row.get("vs_fixed_lo", -1) > 0 and row.get("vs_pace_lo", -1) > 0)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "x1_transfer.csv", index=False)
    md = ["# X1: agents run in markets they were not trained on (best checkpoints, 200 nights)", "",
          "Transfer = profit relative to the target market's own agents (same regime). "
          "Robust = transfer interval above -5% and beats the target's best fixed price and pace rule.", "",
          "| source | target | changed | regime | transfer [95% CI] | vs fixed best | vs pace | robust |",
          "|---|---|---|---|---|---|---|---|"]
    f = lambda v, l, h: f"{v:+.1%} [{l:+.1%}, {h:+.1%}]" if pd.notna(v) else "n/a"
    for _, r in df.sort_values(["kind", "target", "regime", "source"]).iterrows():
        md.append(f"| {r.source} | {r.target} | {r.kind} | {r.regime} | {f(r.transfer, r.lo, r.hi)} | "
                  f"{f(r.get('vs_fixed'), r.get('vs_fixed_lo'), r.get('vs_fixed_hi'))} | "
                  f"{f(r.get('vs_pace'), r.get('vs_pace_lo'), r.get('vs_pace_hi'))} | {'yes' if r.robust else 'no'} |")
    md += ["", "## Summary by kind of misspecification", "",
           "| changed | pairs | median transfer | worst transfer | robust pairs | beats fixed best | beats pace |",
           "|---|---|---|---|---|---|---|"]
    for k, g in df.groupby("kind"):
        md.append(f"| {k} | {len(g)} | {g.transfer.median():+.1%} | {g.transfer.min():+.1%} | "
                  f"{int(g.robust.sum())}/{len(g)} | {int((g.get('vs_fixed_lo', pd.Series(dtype=float)) > 0).sum())}/{len(g)} | "
                  f"{int((g.get('vs_pace_lo', pd.Series(dtype=float)) > 0).sum())}/{len(g)} |")
    # final vs best checkpoint, own market, k = all runs (as E4)
    fin = x[(x["checkpoint"] == "final") & (x["agent_preset"] == x["target"])]
    if len(fin):
        md += ["", "## Final vs best checkpoint, own market", "", "| market | regime | best | final | change |", "|---|---|---|---|---|"]
        for (p, reg), g in fin.groupby(["agent_preset", "regime"]):
            b = best[(best["agent_preset"] == p) & (best["target"] == p) & (best["regime"] == reg)
                     & best["seed"].isin(g["seed"].unique())]["profit"].mean()
            md.append(f"| {p} | {reg} | {b:,.0f} | {g['profit'].mean():,.0f} | {g['profit'].mean() / b - 1:+.1%} |")
    (RES / "x1_transfer.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-40:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
