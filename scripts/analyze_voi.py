"""Value-of-information map for the pre-registered Demand v2 grid
(docs/preregistration_stage2.md §3, §6, §8).

Inputs : data/results/stage2_results.csv (rows written by scripts/eval_grid.py)
         data/results/v2_episodes/<preset>_<regime>_s<seed>.csv (per-episode learner
         profit for every policy, common evaluation seeds)
Outputs: data/results/voi_map.json, data/results/voi_map.md, data/figures/voi_map.png

Definitions (per cell = preset):
  Pi_r          mean PPO best-checkpoint profit under regime r, averaged over training seeds
  VOI_r         (Pi_r - Pi_blind) / Pi_blind
  EVPI          (Pi_bench - Pi_blind) / Pi_blind, bench = informed benchmark (rollout; not a
                proven ceiling for rosters R0/R1) - reported with that label
  material      VOI_full >= 0.03 AND the 95% paired bootstrap interval of (full - blind)
                per-episode profit, paired on evaluation seed within training seed and
                pooled over training seeds, excludes 0
Hypothesis verdicts (§8): supported / contradicted / inconclusive from adjacent-cell
orderings with non-overlapping bootstrap intervals of VOI_full.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "data" / "results" / "stage2_results.csv"
EPI = REPO / "data" / "results" / "v2_episodes"
OUT_JSON = REPO / "data" / "results" / "voi_map.json"
OUT_MD = REPO / "data" / "results" / "voi_map.md"
OUT_PNG = REPO / "data" / "figures" / "voi_map.png"
THRESHOLD = 0.03
B = 4000
RUN_RE = re.compile(r"^(v2_[A-Za-z0-9_]+?)_(blind|lagged|full)(?:_s(\d+))?$")

CELLS = {  # preset -> (tightness, roster, sigma label)
    "v2_loose_R0": ("loose", "R0", "sigma_hat"), "v2_medium_R0": ("medium", "R0", "sigma_hat"),
    "v2_tight_R0": ("tight", "R0", "sigma_hat"), "v2_loose_R1": ("loose", "R1", "sigma_hat"),
    "v2_medium_R1": ("medium", "R1", "sigma_hat"), "v2_tight_R1": ("tight", "R1", "sigma_hat"),
    "v2_medium_R1_sigma0": ("medium", "R1", "sigma_0"), "v2_medium_R1_sigmahi": ("medium", "R1", "sigma_hi"),
}


def load_episodes() -> dict[tuple, pd.Series]:
    """(preset, regime, seed) -> per-episode PPO profit indexed by evaluation seed."""
    out = {}
    for f in EPI.glob("*.csv"):
        m = RUN_RE.match(f.stem)
        if not m:
            continue
        df = pd.read_csv(f)
        col = [c for c in df.columns if c.startswith("PPO s")]
        if col:
            out[(m.group(1), m.group(2), int(m.group(3) or 0))] = df.set_index("seed_id")[col[0]]
    return out


def paired_bootstrap(eps: dict, preset: str, r: str, rng) -> dict:
    """Paired (r - blind) per-episode differences pooled over training seeds present in both."""
    pairs = []
    for (p, reg, s), full in eps.items():
        if p == preset and reg == r and (preset, "blind", s) in eps:
            blind = eps[(preset, "blind", s)]
            idx = full.index.intersection(blind.index)
            pairs.append(pd.DataFrame({"d": full.loc[idx].to_numpy() - blind.loc[idx].to_numpy(),
                                       "b": blind.loc[idx].to_numpy(), "seed": s}, index=idx))
    if not pairs:
        return {"n_pairs": 0}
    d = pd.concat(pairs)
    # resample evaluation episodes (rows) with replacement; VOI = mean diff / mean blind
    n = len(d); dv = d["d"].to_numpy(); bv = d["b"].to_numpy()
    boots = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        boots[i] = dv[idx].mean() / bv[idx].mean()
    return {"n_pairs": int(n), "n_train_seeds": int(d["seed"].nunique()),
            "voi_point": float(dv.mean() / bv.mean()),
            "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)),
            "diff_mean_usd": float(dv.mean()), "diff_se_usd": float(dv.std(ddof=1) / np.sqrt(n))}


def main() -> int:
    if not RES.exists():
        print("no results yet"); return 1
    res = pd.read_csv(RES)
    res = res[res["preset"].isin(CELLS)]
    eps = load_episodes()
    rng = np.random.default_rng(7)
    cells = {}
    for preset, (tight, roster, sig) in CELLS.items():
        sub = res[res["preset"] == preset]
        if sub.empty:
            continue
        ppo = sub[sub["policy"].str.startswith("PPO")]
        pi = ppo.groupby("regime")["profit_mean"].agg(["mean", "count"])
        if "blind" not in pi.index:
            continue
        blind = float(pi.loc["blind", "mean"])
        bench = sub[sub["policy"].str.contains("Informed")].groupby("regime")["profit_mean"].mean()
        bench_v = float(bench.get("blind", bench.mean())) if len(bench) else float("nan")
        fixed = sub[sub["policy"].str.startswith("Fixed best")]["profit_mean"].mean()
        replay = sub[sub["policy"] == "Empirical replay"]["profit_mean"].mean()
        cell = {"tightness": tight, "roster": roster, "sigma": sig, "pi_blind": blind,
                "n_seeds": {r: int(pi.loc[r, "count"]) for r in pi.index},
                "pi": {r: float(pi.loc[r, "mean"]) for r in pi.index},
                "voi": {r: float(pi.loc[r, "mean"]) / blind - 1.0 for r in pi.index if r != "blind"},
                "evpi_benchmark": bench_v / blind - 1.0 if blind else float("nan"),
                "benchmark_is_ceiling": False,
                "ppo_blind_vs_fixed_best": blind / fixed - 1.0 if fixed else float("nan"),
                "ppo_blind_vs_replay": blind / replay - 1.0 if replay else float("nan")}
        for r in ("full", "lagged"):
            if r in pi.index:
                bs = paired_bootstrap(eps, preset, r, rng)
                cell[f"bootstrap_{r}"] = bs
                if r == "full" and bs.get("n_pairs"):
                    cell["material"] = bool(bs["voi_point"] >= THRESHOLD and bs["ci_lo"] > 0)
        cells[preset] = cell

    # ---- hypothesis verdicts from adjacent cells (VOI_full with bootstrap CIs)
    def voi_ci(p):
        c = cells.get(p, {}).get("bootstrap_full", {})
        return (c.get("voi_point"), c.get("ci_lo"), c.get("ci_hi")) if c.get("n_pairs") else None

    def compare(hi, lo):  # predicted: VOI(hi) > VOI(lo)
        a, b = voi_ci(hi), voi_ci(lo)
        if a is None or b is None:
            return "missing"
        if a[1] > b[2]:
            return "supported"
        if b[1] > a[2]:
            return "contradicted"
        return "inconclusive"

    def verdict(pairs):
        outcomes = [compare(h, l) for h, l in pairs]
        if any(o == "missing" for o in outcomes):
            return "incomplete", outcomes
        if all(o == "supported" for o in outcomes):
            return "supported", outcomes
        if any(o == "contradicted" for o in outcomes):
            return "contradicted", outcomes
        return "inconclusive", outcomes

    hyp = {
        "H2_rival_informedness": verdict([(f"v2_{t}_R1", f"v2_{t}_R0") for t in ("loose", "medium", "tight")]),
        "H3_tightness_R1": verdict([("v2_tight_R1", "v2_medium_R1"), ("v2_medium_R1", "v2_loose_R1")]),
        "H3_tightness_R0": verdict([("v2_tight_R0", "v2_medium_R0"), ("v2_medium_R0", "v2_loose_R0")]),
        "H4_volatility": verdict([("v2_medium_R1_sigmahi", "v2_medium_R1"), ("v2_medium_R1", "v2_medium_R1_sigma0")]),
    }
    h5 = cells.get("v2_medium_R1", {})
    if "lagged" in h5.get("voi", {}) and "full" in h5.get("voi", {}):
        hyp["H5_lag"] = ("consistent" if h5["voi"]["lagged"] <= h5["voi"]["full"] + 1e-9 else "violated",
                         {"voi_lagged": h5["voi"]["lagged"], "voi_full": h5["voi"]["full"]})
    # H1 (constant level AND uninformed rivals -> VOI ~ 0) has no v2 cell: the sigma_0 arm sits at the
    # headline cell with INFORMED rivals. It rests on the v1 evidence (blind ~ lagged in stage2_results v1 rows).
    hyp["H1_baseline_v1_evidence"] = ("not tested in v2 grid; v1 result stands",
                                      {"sigma0_informed_rivals_voi_full": cells.get("v2_medium_R1_sigma0", {}).get("voi", {}).get("full")})

    out = {"threshold": THRESHOLD, "bootstrap_draws": B, "cells": cells, "hypotheses": hyp}
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    # ---- markdown table
    lines = ["# Value of the competitor price tape (Demand v2 grid)", "",
             f"Material = VOI_full >= {THRESHOLD:.0%} and paired 95% bootstrap CI excludes 0. "
             "EVPI uses the informed rollout benchmark (not a proven ceiling).", "",
             "| cell | tightness | roster | sigma | Pi_blind | VOI_full | 95% CI | VOI_lagged | EVPI (bench) | blind vs fixed best | blind vs replay | material | seeds (blind/full) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, c in cells.items():
        bf = c.get("bootstrap_full", {})
        ci = f"[{bf['ci_lo']:+.1%}, {bf['ci_hi']:+.1%}]" if bf.get("n_pairs") else "n/a"
        lines.append(f"| {p} | {c['tightness']} | {c['roster']} | {c['sigma']} | {c['pi_blind']:,.0f} | "
                     f"{c['voi'].get('full', float('nan')):+.1%} | {ci} | {c['voi'].get('lagged', float('nan')):+.1%} | "
                     f"{c['evpi_benchmark']:+.1%} | {c['ppo_blind_vs_fixed_best']:+.1%} | {c['ppo_blind_vs_replay']:+.1%} | "
                     f"{c.get('material', 'n/a')} | {c['n_seeds'].get('blind', 0)}/{c['n_seeds'].get('full', 0)} |")
    lines += ["", "## Hypothesis verdicts (§8 rules)", ""]
    for k, v in hyp.items():
        lines.append(f"- **{k}**: {v[0]}  ({v[1]})")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- heatmap tightness x roster of VOI_full (sigma_hat cells)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tights, rosters = ["loose", "medium", "tight"], ["R0", "R1"]
        M = np.full((len(rosters), len(tights)), np.nan)
        for p, c in cells.items():
            if c["sigma"] == "sigma_hat" and "full" in c["voi"]:
                M[rosters.index(c["roster"]), tights.index(c["tightness"])] = 100 * c["voi"]["full"]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        im = ax.imshow(M, cmap="RdYlGn", vmin=-5, vmax=max(5, np.nanmax(M) if np.isfinite(np.nanmax(M)) else 5))
        ax.set_xticks(range(len(tights))); ax.set_xticklabels([f"{t}\n({ {'loose':150,'medium':100,'tight':60}[t]} rooms)" for t in tights])
        ax.set_yticks(range(len(rosters))); ax.set_yticklabels(["R0 uninformed\npace/matcher/ZI", "R1 informed hotel\n+ shocked pace"])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    c = cells[[p for p, cc in cells.items() if cc["tightness"] == tights[j] and cc["roster"] == rosters[i] and cc["sigma"] == "sigma_hat"][0]]
                    star = "*" if c.get("material") else ""
                    ax.text(j, i, f"{M[i, j]:+.1f}%{star}", ha="center", va="center", fontsize=11)
        ax.set_title("Value of the competitor price tape: PPO full vs blind (% of blind profit)\n* = material per pre-registered rule")
        fig.colorbar(im, ax=ax, label="VOI_full (%)")
        OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(OUT_PNG, dpi=150); plt.close(fig)
        print(f"figure -> {OUT_PNG}")
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)
    print(f"saved -> {OUT_JSON}, {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
