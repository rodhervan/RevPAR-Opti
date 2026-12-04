"""General competitive hotel market framework (Stage 2).

One learning agent prices against configurable rule-based competitors;
customers arrive and choose hotels according to user-supplied distributions.
Design: docs/market_framework_design.md.
"""

from .config import DemandConfig, ExperimentConfig, HotelConfig, MarketConfig
from .env import CompetitiveHotelMarketEnv

__all__ = [
    "CompetitiveHotelMarketEnv",
    "DemandConfig",
    "ExperimentConfig",
    "HotelConfig",
    "MarketConfig",
]
