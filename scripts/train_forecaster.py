"""Train the standalone LSTM demand forecaster for each market (pre-registration §17.4).

Writes data/forecasters/<market key>.pt and appends a fit report (held-out RMSE of the log
demand level, against a constant forecast) to data/forecasters/report.csv.

Usage: python scripts/train_forecaster.py [--presets P ...] [--nights 3000]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from revpar.market.config import get_preset
from revpar.market.forecast import STORE, market_key, train

CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=CELLS)
    ap.add_argument("--nights", type=int, default=3000)
    args = ap.parse_args()
    for p in args.presets:
        cfg = get_preset(p, information_regime="lagged")
        t0 = time.time()
        rep = train(cfg, nights=args.nights)
        rep.update(preset=p, key=market_key(cfg), nights=args.nights, minutes=round((time.time() - t0) / 60, 1))
        f = STORE / f"report_{p}.csv"
        pd.DataFrame([rep]).to_csv(f, index=False)
        print(f"{p}: held-out RMSE log level {rep['val_rmse_log_level']:.4f} "
              f"(constant {rep['val_rmse_constant']:.4f}), {rep['minutes']} min -> {Path(rep['file']).name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
