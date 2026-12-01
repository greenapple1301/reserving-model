"""
Data access.

Source: the CAS Loss Reserve Database (Meyers & Shi), Schedule P triangles
filed with the NAIC. Distributed offline with the `chainladder` package, so
this analysis is fully reproducible with no network access and no proprietary
data.

The medical malpractice (occurrence) line is used throughout: 34 carriers,
accident years 1988-1997, ten development periods, net paid losses and net
earned premium.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import Triangle

LOB_CHOICES = ("medmal", "ppauto", "wkcomp", "comauto", "othliab", "prodliab")


def load_industry_triangle(
    lob: str = "medmal", measure: str = "CumPaidLoss"
) -> tuple[Triangle, np.ndarray, pd.DataFrame]:
    """
    Aggregate the CAS Loss Reserve Database to an industry triangle.

    Returns
    -------
    triangle : cumulative paid loss triangle
    premium  : net earned premium by accident year
    raw      : the aggregated frame, for provenance reporting

    Aggregating across carriers is a deliberate choice. Single-company
    triangles in this database are small enough that one large claim
    dominates a development factor; the industry aggregate is the level at
    which the chain ladder's variance assumptions have a chance of holding.
    The cost is that a genuine mix shift between carriers is invisible.
    """
    if lob not in LOB_CHOICES:
        raise ValueError(f"lob must be one of {LOB_CHOICES}")

    import chainladder as cl

    clrd = cl.load_sample("clrd")
    sub = clrd[clrd["LOB"] == lob].sum()

    paid = sub[measure].to_frame(origin_as_datetime=False)
    paid.index = [int(str(x)[:4]) for x in paid.index]
    paid.columns = [int(c) for c in paid.columns]

    prem = sub["EarnedPremNet"].latest_diagonal.to_frame(origin_as_datetime=False)
    premium = prem.iloc[:, 0].to_numpy(dtype=float)

    tri = Triangle.from_frame(paid)
    return tri, premium, paid


def provenance(lob: str = "medmal") -> dict:
    """Provenance block reproduced in every figure caption and the report."""
    import chainladder as cl

    clrd = cl.load_sample("clrd")
    sub = clrd[clrd["LOB"] == lob]
    return {
        "source": "CAS Loss Reserve Database (NAIC Schedule P)",
        "line_of_business": lob,
        "n_carriers": int(sub.index["GRNAME"].nunique()),
        "measure": "net cumulative paid loss, USD thousands",
        "accident_years": "1988-1997",
        "development_periods": 10,
        "is_synthetic": False,
    }
