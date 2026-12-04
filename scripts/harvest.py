"""Run one daily rate snapshot.

Usage:
    python scripts/harvest.py                 # full universe
    python scripts/harvest.py --limit 3      # smoke test
    python scripts/harvest.py --city NYC     # restrict to one city

Requires the package to be importable: `pip install -e .` from the repo root.
"""

from __future__ import annotations

import argparse
import logging
import sys

from revpar.data_gathering.config import HarvestConfig
from revpar.data_gathering.harvest import harvest
from revpar.data_gathering.sources import XoteloSource
from revpar.data_gathering.sources.base import SourceUnavailable


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily hotel rate snapshot")
    parser.add_argument("--city", action="append", default=None,
                        help="restrict to city code(s) from the universe file")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N hotels (smoke test)")
    parser.add_argument("--pause", type=float, default=None,
                        help="override politeness delay between requests (s)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    overrides = {}
    if args.city:
        overrides["cities"] = tuple(args.city)
    if args.pause is not None:
        overrides["request_pause_s"] = args.pause
    cfg = HarvestConfig(**overrides)

    source = XoteloSource(
        currency=cfg.currency,
        adults=cfg.adults,
        timeout_s=cfg.timeout_s,
        max_retries=cfg.max_retries,
    )
    try:
        outs = harvest(source, cfg, limit_hotels=args.limit)
    except SourceUnavailable as exc:
        # Upstream outage: fail the job (red in Actions) with a one-line reason.
        logging.error("%s", exc)
        return 1
    for out in outs:
        print(f"Snapshot written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
