"""Out-of-time stability of the calibration targets (pre-registration §25, 2026-11-07).

Recomputes the 8 calibration moments and the 5 held-out statistics of scripts/validate_market.py on the NYC captures
of three windows (calibration: captures <= the frozen cutoff 2026-09-21; post-cutoff; all), with the frozen code and
definitions. The simulated statistics are those of data/calibration/market_v2_validation.json (no re-run, no
recalibration). Post-cutoff minus calibration differences get 95 % intervals from a bootstrap over stay nights.
Usage : python scripts/oot_calibration_check.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import validate_market as vm  # noqa: E402
from revpar.market.calibration import SNAPSHOT_CUTOFF  # noqa: E402

KEYS = vm.CALIB_KEYS
SCALE = {k: (0.05 if k.startswith("pct") else 0.03) for k in KEYS}
B = 1000


def full_tape() -> pd.DataFrame:
    """The frozen empirical tape, built from every capture instead of those up to the cutoff."""
    vm.snapshot_files = lambda repo: sorted(glob.glob(str(repo / "data" / "snapshots" / "*.csv")))
    tape = vm.empirical_tape()
    tape["capture"] = pd.to_datetime(tape["night"]) - pd.to_timedelta(tape["lead"], unit="D")
    return tape


def pairs(tape: pd.DataFrame) -> pd.DataFrame:
    """Price changes between consecutive grid leads of one hotel and night (as in vm.moments_from_tape)."""
    av = tape[tape["available"]].sort_values(["hotel", "night", "lead"], ascending=[True, True, False])
    g = av.groupby(["hotel", "night"])
    av = av.assign(prev=g["price"].shift(1)).dropna(subset=["prev"])
    return av.assign(pct=av["price"] / av["prev"] - 1.0)[["night", "pct"]]


def change_moments(pct: np.ndarray) -> dict:
    return {"share_unchanged": float((np.abs(pct) < 0.005).mean()),
            **{f"pct_q{q:02d}": float(np.quantile(pct, q / 100)) for q in (5, 25, 50, 75, 95)},
            "share_drop_gt20": float((pct < -0.20).mean()), "share_rise_gt20": float((pct > 0.20).mean())}


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    """95 % intervals for moment(b) - moment(a), resampling stay nights within each window."""
    ga = {n: g["pct"].values for n, g in a.groupby("night")}
    gb = {n: g["pct"].values for n, g in b.groupby("night")}
    na, nb = list(ga), list(gb)
    out = {k: [] for k in KEYS}
    for _ in range(B):
        xa = np.concatenate([ga[n] for n in rng.choice(na, len(na))])
        xb = np.concatenate([gb[n] for n in rng.choice(nb, len(nb))])
        ma, mb = change_moments(xa), change_moments(xb)
        for k in KEYS:
            out[k].append(mb[k] - ma[k])
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in out.items()}


def main() -> int:
    frozen = json.loads((ROOT / "data" / "calibration" / "market_v2_validation.json").read_text(encoding="utf-8"))
    sim = frozen["simulated"]
    tape = full_tape()
    cut = pd.Timestamp(SNAPSHOT_CUTOFF)
    windows = {"calibration": tape[tape["capture"] <= cut], "post_cutoff": tape[tape["capture"] > cut],
               "all": tape}
    res, prs = {}, {}
    for name, t in windows.items():
        emp = vm.moments_from_tape(t, min_hotels_disp=15)
        emp["dispersion_by_bucket"] = vm.matched_dispersion(t)
        res[name] = {"emp": emp, "holdout": vm.holdout_table(sim, emp), "distance": vm.calib_distance(sim, emp),
                     "captures": int(t["capture"].nunique()), "nights": int(t["night"].nunique())}
        prs[name] = pairs(t)

    # code check: the calibration window must reproduce the frozen empirical moments
    for k in KEYS:
        assert abs(res["calibration"]["emp"]["changes"][k] - frozen["empirical"]["changes"][k]) < 1e-9, k
    ci = boot_diff(prs["calibration"], prs["post_cutoff"], np.random.default_rng(0))

    rows = []
    for k in KEYS:
        c, p, a = (res[w]["emp"]["changes"][k] for w in ("calibration", "post_cutoff", "all"))
        rows.append({"kind": "calibration moment", "statistic": k, "calibration": c, "post_cutoff": p, "all": a,
                     "simulated": sim["changes"][k], "diff_post_minus_calib": p - c, "diff_lo": ci[k][0],
                     "diff_hi": ci[k][1], "scale": SCALE[k], "stable": abs(p - c) <= SCALE[k]})
    for i, h in enumerate(res["calibration"]["holdout"]):
        hp, ha = res["post_cutoff"]["holdout"][i], res["all"]["holdout"][i]
        rows.append({"kind": "held-out statistic", "statistic": h["moment"], "calibration": h["empirical"],
                     "post_cutoff": hp["empirical"], "all": ha["empirical"], "simulated": h["simulated"],
                     "pass_calibration": h["pass"], "pass_post_cutoff": hp["pass"], "pass_all": ha["pass"],
                     "stable": h["pass"] == hp["pass"]})
    out = pd.DataFrame(rows)
    path = ROOT / "data" / "results" / "oot_calibration_check.csv"
    out.to_csv(path, index=False)

    for w in windows:
        print(f"{w:12s} captures {res[w]['captures']:3d}  nights {res[w]['nights']:3d}  "
              f"pairs {res[w]['emp']['changes']['n_pairs']:5d}  sell-out {res[w]['emp']['sellout_share']:.3f}  "
              f"calibration distance of the frozen simulator {res[w]['distance']:.1f}")
    pd.set_option("display.width", 250)
    print(out.drop(columns=["kind"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    moments_ok = bool(out.loc[out.kind == "calibration moment", "stable"].all())
    verdicts_ok = bool(out.loc[out.kind == "held-out statistic", "stable"].all())
    print(f"\nall 8 moments stable: {moments_ok} | held-out verdicts unchanged: {verdicts_ok} | "
          f"targets hold out of time: {moments_ok and verdicts_ok}")
    print("saved", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
