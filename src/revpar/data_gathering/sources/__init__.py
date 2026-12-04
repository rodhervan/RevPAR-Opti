"""Rate sources. Each source implements the RateSource protocol in base.py."""

from .base import RateQuote, RateSource
from .xotelo import XoteloSource

__all__ = ["RateQuote", "RateSource", "XoteloSource"]
