"""Analysis of the §17 planning policies against the agents and the clairvoyant.

Per base market, on the 200 fixed-customer nights:
  - mean profit, mean of the worst 10% of nights, share of the clairvoyant, for every planner,
    the §14 lagged PPO, the §16.1 tuned PPO and PPO-LSTM;
  - lagged PPO relative to each planner: bootstrap of PPO's training seeds and of the nights
    (paired by night; planners are deterministic given the night);
  - attainable share = lagged PPO / informed SAA, same bootstrap;
  - the §17 interpretation rules, per market and as counts.

Inputs: HPC/results/crn_planning/<preset>/policies.csv, HPC/results/crn/<preset>/,
        HPC/results/crn_algos/{ppo,ppo_lstm}/<preset>/policies.csv
Output: HPC/results/crn_planning/report.md, summary.csv
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
PLANNERS = ["miope (informado)", "miope (realista)", "miope (justo)", "DLP (informado)", "DLP (realista)",
            "DLP (justo)", "SAA (informado)", "SAA (realista)", "SAA (justo)"]
B, WORST = 4000, 20


def worst(x: np.ndarray) -> float:
    return float(np.sort(x)[:WORST].mean())


def agent_matrix(f: Path, label: str, nights) -> np.ndarray | None:
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=["policy", "regime", "seed", "seed_id", "profit"])
    d = d[(d.policy == label) & (d.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
    return d.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy() if len(d) else None


def ratio(A: np.ndarray, b: np.ndarray, key: str) -> tuple[float, float, float]:
    """mean(A) / mean(b) - 1 with A seeds x nights, b nights; resample seeds, then nights."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    n = len(b)
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        d[i] = A[rng.integers(0, len(A), len(A))][:, idx].mean() / b[idx].mean() - 1
    return float(A.mean() / b.mean() - 1), *map(float, np.quantile(d, [0.025, 0.975]))


def main() -> int:
    rows, md = [], ["# Planning policies and realistic ceiling (pre-registration §17)", "",
                    "Fixed-customer nights 70000-70199, 6 base markets. PPO = §14 lagged agent (30 seeds). "
                    "Intervals: bootstrap of PPO's seeds and of nights (paired by night).", ""]
    verdicts = {"beats_dlp": 0, "beats_saa_real": 0, "near_ceiling": 0, "headroom": 0}
    for c in CELLS:
        pl = pd.read_csv(RES / "crn_planning" / c / "policies.csv", usecols=["policy", "seed_id", "profit"])
        orc = pd.read_csv(RES / "crn" / c / "oracle.csv").drop_duplicates("seed_id").set_index("seed_id")["profit"]
        nights = sorted(orc.index)
        o = orc.loc[nights].to_numpy()
        P = agent_matrix(RES / "crn" / c / "policies.csv", "PPO", nights)
        agents = {"PPO (rezagado, §14)": P,
                  "PPO ajustado (§16.1)": agent_matrix(RES / "crn_algos" / "ppo" / c / "policies.csv", "PPO-tuned", nights),
                  "PPO-LSTM (§16.1)": agent_matrix(RES / "crn_algos" / "ppo_lstm" / c / "policies.csv", "PPO-LSTM", nights)}
        plan = {p: g.drop_duplicates("seed_id").set_index("seed_id")["profit"].reindex(nights).to_numpy()
                for p, g in pl.groupby("policy")}
        md += [f"## {c}  (clairvoyant {o.mean():,.0f} per night)", "",
               "| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |",
               "|---|---|---|---|---|"]
        for name, M in agents.items():
            if M is not None:
                md.append(f"| {name} | {M.mean():,.0f} | {np.mean([worst(m) for m in M]):,.0f} | {M.mean() / o.mean():.1%} | |")
                rows.append({"preset": c, "policy": name, "mean": M.mean(), "worst10": np.mean([worst(m) for m in M]),
                             "share": M.mean() / o.mean()})
        res = {}
        for p in PLANNERS:
            b = plan.get(p)
            if b is None or np.isnan(b).any():
                md.append(f"| {p} | incomplete | | | |")
                continue
            res[p] = ratio(P, b, f"{c}|{p}")
            t = res[p]
            md.append(f"| {p} | {b.mean():,.0f} | {worst(b):,.0f} | {b.mean() / o.mean():.1%} | "
                      f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}] |")
            rows.append({"preset": c, "policy": p, "mean": b.mean(), "worst10": worst(b), "share": b.mean() / o.mean(),
                         "ppo_vs": t[0], "ppo_vs_lo": t[1], "ppo_vs_hi": t[2]})
        if "SAA (informado)" in res:
            a = res["SAA (informado)"]
            att = (1 + a[0], 1 + a[1], 1 + a[2])           # PPO / informed SAA
            # §17: "at or above" = PPO's interval vs the realistic planner is not entirely below 0
            beats_dlp = "DLP (realista)" in res and res["DLP (realista)"][2] >= 0
            beats_saa_r = "SAA (realista)" in res and res["SAA (realista)"][2] >= 0
            sig = {p: res[p][1] > 0 for p in ("DLP (realista)", "SAA (realista)") if p in res}
            near = att[0] >= 0.95
            headroom = a[2] < 0 and a[0] <= -0.03 / 1.03     # informed SAA >= 3% above PPO, CI excludes 0
            verdicts["beats_dlp"] += beats_dlp
            verdicts["beats_saa_real"] += beats_saa_r
            verdicts["near_ceiling"] += near
            verdicts["headroom"] += headroom
            md += ["", f"Attainable share (PPO / informed SAA): **{att[0]:.1%}** [{att[1]:.1%}, {att[2]:.1%}]. "
                   f"PPO at or above realistic DLP: {'yes' if beats_dlp else 'no'}"
                   f"{' (significantly better)' if sig.get('DLP (realista)') else ''}; at or above realistic SAA: "
                   f"{'yes' if beats_saa_r else 'no'}{' (significantly better)' if sig.get('SAA (realista)') else ''}; "
                   f"near the ceiling (≥ 95%): {'yes' if near else 'no'}; "
                   f"headroom (informed SAA ≥ 3% above PPO): {'yes' if headroom else 'no'}."]
        if "SAA (justo)" in res and "DLP (justo)" in res:     # §17.1: same information as the agent
            f_saa, f_dlp = res["SAA (justo)"], res["DLP (justo)"]
            fair = {"dlp": f_dlp[2] >= 0, "saa": f_saa[2] >= 0,
                    "dlp_sig": f_dlp[1] > 0, "saa_sig": f_saa[1] > 0,
                    "headroom": f_saa[2] < 0 and f_saa[0] <= -0.03 / 1.03}
            for k in ("dlp", "saa", "headroom"):
                verdicts[f"fair_{k}"] = verdicts.get(f"fair_{k}", 0) + fair[k]
            att_f = (1 + f_saa[0], 1 + f_saa[1], 1 + f_saa[2])
            tuned = agents.get("PPO ajustado (§16.1)")
            t_line = ""
            if tuned is not None:
                tt = ratio(tuned, plan["SAA (justo)"], f"{c}|tuned|SAA (justo)")
                t_line = f" Tuned PPO / fair SAA (exploratory): {1 + tt[0]:.1%} [{1 + tt[1]:.1%}, {1 + tt[2]:.1%}]."
            md += ["", f"**§17.1 (fair planners).** PPO / fair SAA: **{att_f[0]:.1%}** [{att_f[1]:.1%}, {att_f[2]:.1%}]. "
                   f"PPO at or above fair DLP: {'yes' if fair['dlp'] else 'no'}"
                   f"{' (significantly better)' if fair['dlp_sig'] else ''}; at or above fair SAA: "
                   f"{'yes' if fair['saa'] else 'no'}{' (significantly better)' if fair['saa_sig'] else ''}; "
                   f"fair SAA ≥ 3% above PPO: {'yes' if fair['headroom'] else 'no'}.{t_line}"]
        md.append("")
    md += ["## §17 interpretation (counts over the 6 markets)", "",
           f"- PPO at or above realistic DLP: {verdicts['beats_dlp']}/6",
           f"- PPO at or above realistic SAA: {verdicts['beats_saa_real']}/6",
           f"- Attainable share ≥ 95% (near the realistic ceiling): {verdicts['near_ceiling']}/6",
           f"- Informed SAA ≥ 3% above PPO (room to improve): {verdicts['headroom']}/6", "",
           "## §17.1 interpretation: fair planners, same information as the agent (counts over the 6 markets)", "",
           f"- PPO at or above fair DLP: {verdicts.get('fair_dlp', 0)}/6",
           f"- PPO at or above fair SAA: {verdicts.get('fair_saa', 0)}/6",
           f"- Fair SAA ≥ 3% above PPO (demonstrated room to improve): {verdicts.get('fair_headroom', 0)}/6", ""]
    out = RES / "crn_planning"
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
