"""Reserving methods for long-tail liability, built from first principles."""

from .core import (
    ChainLadderResult,
    Triangle,
    bornhuetter_ferguson,
    chain_ladder,
    cumulative_factors,
    development_factors,
    implied_loss_ratios,
)
from .data import load_industry_triangle, provenance
from .mack import MackResult, calendar_year_residuals, mack
from .bootstrap import BootstrapResult, odp_bootstrap

__version__ = "0.1.0"
__all__ = [
    "Triangle", "ChainLadderResult", "chain_ladder", "development_factors",
    "cumulative_factors", "bornhuetter_ferguson", "implied_loss_ratios",
    "load_industry_triangle", "provenance",
    "mack", "MackResult", "calendar_year_residuals",
    "odp_bootstrap", "BootstrapResult",
]
