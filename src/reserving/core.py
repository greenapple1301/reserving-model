"""
Deterministic reserving methods, implemented from first principles.

Nothing here calls a reserving library. The `chainladder` package is used
elsewhere in this repository only to supply the CAS Loss Reserve Database and
to independently check the numbers produced here - if the two disagree, this
implementation is wrong and the test suite says so.

Notation follows Mack (1993):

    C[i, k]   cumulative loss for accident year i at development age k
    I         number of accident years (and of development periods)
    f[k]      volume-weighted development factor from age k to k+1
    S[k]      sum of C[i, k] over the accident years that have both k and k+1
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Triangle
# --------------------------------------------------------------------------
@dataclass
class Triangle:
    """
    A cumulative loss triangle.

    `values` is (I x K) with NaN in the lower-right (unobserved) corner.
    Rows are accident years, columns development ages in increasing order.
    """

    values: np.ndarray
    origin: np.ndarray
    development: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "Triangle":
        return cls(
            values=df.to_numpy(dtype=float),
            origin=np.asarray(df.index),
            development=np.asarray(df.columns),
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, index=self.origin, columns=self.development)

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @property
    def latest(self) -> np.ndarray:
        """Most recent observed cumulative loss for each accident year."""
        out = np.full(self.shape[0], np.nan)
        for i in range(self.shape[0]):
            obs = np.flatnonzero(~np.isnan(self.values[i]))
            if obs.size:
                out[i] = self.values[i, obs[-1]]
        return out

    @property
    def latest_age_index(self) -> np.ndarray:
        """Column index of the latest observed entry per accident year."""
        return np.array(
            [np.flatnonzero(~np.isnan(row))[-1] for row in self.values], dtype=int
        )

    def incremental(self) -> np.ndarray:
        """Incremental (period-by-period) losses."""
        inc = np.diff(self.values, axis=1, prepend=0.0)
        inc[:, 0] = self.values[:, 0]
        inc[np.isnan(self.values)] = np.nan
        return inc

    def link_ratios(self) -> pd.DataFrame:
        """Individual age-to-age ratios C[i, k+1] / C[i, k]."""
        v = self.values
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = v[:, 1:] / v[:, :-1]
        cols = [f"{a}-{b}" for a, b in zip(self.development[:-1], self.development[1:])]
        return pd.DataFrame(lr, index=self.origin, columns=cols)


# --------------------------------------------------------------------------
# Development factors
# --------------------------------------------------------------------------
def development_factors(
    tri: Triangle, average: str = "volume", n_periods: int | None = None
) -> np.ndarray:
    """
    Age-to-age development factors.

    average:
        "volume"  - volume-weighted (the chain ladder / Mack estimator)
        "simple"  - unweighted mean of individual link ratios
        "median"  - median of individual link ratios, robust to one bad year

    n_periods limits the estimate to the most recent n diagonals, which is how
    a reserving actuary responds to a change in mix or claims handling. None
    uses all available data.

    The choice of average is a stated assumption, not a detail. Volume
    weighting is the default because it is the estimator under which Mack's
    standard errors are derived.
    """
    v = tri.values
    I, K = v.shape
    f = np.full(K - 1, np.nan)

    for k in range(K - 1):
        num = v[:, k + 1]
        den = v[:, k]
        mask = ~np.isnan(num) & ~np.isnan(den) & (den > 0)
        if n_periods is not None:
            rows = np.flatnonzero(mask)
            mask = np.zeros_like(mask)
            mask[rows[-n_periods:]] = True
        if mask.sum() == 0:
            continue

        if average == "volume":
            f[k] = num[mask].sum() / den[mask].sum()
        elif average == "simple":
            f[k] = np.mean(num[mask] / den[mask])
        elif average == "median":
            f[k] = np.median(num[mask] / den[mask])
        else:
            raise ValueError(f"unknown average: {average}")
    return f


def cumulative_factors(f: np.ndarray, tail: float = 1.0) -> np.ndarray:
    """
    Age-to-ultimate factors, from age k to ultimate, including the tail.

    Returns an array of length len(f) + 1 so that cdf[k] develops an accident
    year sitting at development index k all the way to ultimate.
    """
    cdf = np.ones(len(f) + 1)
    cdf[-1] = tail
    for k in range(len(f) - 1, -1, -1):
        cdf[k] = cdf[k + 1] * f[k]
    return cdf


# --------------------------------------------------------------------------
# Chain ladder
# --------------------------------------------------------------------------
@dataclass
class ChainLadderResult:
    ultimate: np.ndarray
    reserve: np.ndarray
    latest: np.ndarray
    factors: np.ndarray
    cdf: np.ndarray
    tail: float
    full_triangle: np.ndarray = field(repr=False)
    origin: np.ndarray = field(repr=False)

    @property
    def total_reserve(self) -> float:
        return float(np.nansum(self.reserve))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "latest_paid": self.latest,
                "cdf_to_ultimate": self.cdf,
                "ultimate": self.ultimate,
                "reserve": self.reserve,
            },
            index=self.origin,
        )


def chain_ladder(
    tri: Triangle,
    average: str = "volume",
    n_periods: int | None = None,
    tail: float = 1.0,
) -> ChainLadderResult:
    """
    Volume-weighted chain ladder with an optional tail factor.

    Squares the triangle by recursively applying the development factors to
    each accident year's latest observed cumulative loss, then applies the
    tail to reach ultimate.
    """
    v = tri.values.copy()
    I, K = v.shape
    f = development_factors(tri, average=average, n_periods=n_periods)
    cdf = cumulative_factors(f, tail=tail)

    full = v.copy()
    for i in range(I):
        obs = np.flatnonzero(~np.isnan(v[i]))
        last = obs[-1]
        for k in range(last, K - 1):
            full[i, k + 1] = full[i, k] * f[k]

    latest = tri.latest
    last_idx = tri.latest_age_index
    ultimate = full[:, -1] * tail
    reserve = ultimate - latest

    return ChainLadderResult(
        ultimate=ultimate,
        reserve=reserve,
        latest=latest,
        factors=f,
        cdf=cdf[last_idx],
        tail=tail,
        full_triangle=full,
        origin=tri.origin,
    )


# --------------------------------------------------------------------------
# Bornhuetter-Ferguson
# --------------------------------------------------------------------------
def bornhuetter_ferguson(
    tri: Triangle,
    premium: np.ndarray,
    a_priori_loss_ratio: float | np.ndarray,
    average: str = "volume",
    tail: float = 1.0,
) -> pd.DataFrame:
    """
    Bornhuetter-Ferguson reserve.

        R_i = premium_i * ELR * (1 - 1/CDF_i)

    BF exists because the chain ladder is unstable for immature accident
    years: a small paid figure at 12 months multiplied by a large development
    factor produces an ultimate driven almost entirely by one noisy number.
    BF replaces that with an exposure-based expectation, weighted by how much
    development is still outstanding.
    """
    f = development_factors(tri, average=average)
    cdf_all = cumulative_factors(f, tail=tail)
    last_idx = tri.latest_age_index
    cdf = cdf_all[last_idx]

    elr = np.full(tri.shape[0], a_priori_loss_ratio, dtype=float)
    pct_unreported = 1.0 - 1.0 / cdf
    reserve = premium * elr * pct_unreported
    latest = tri.latest

    return pd.DataFrame(
        {
            "premium": premium,
            "a_priori_loss_ratio": elr,
            "cdf_to_ultimate": cdf,
            "pct_unpaid": pct_unreported,
            "latest_paid": latest,
            "bf_reserve": reserve,
            "bf_ultimate": latest + reserve,
        },
        index=tri.origin,
    )


def implied_loss_ratios(tri: Triangle, premium: np.ndarray, tail: float = 1.0) -> np.ndarray:
    """Chain ladder ultimate loss ratio by accident year - the BF sense check."""
    cl = chain_ladder(tri, tail=tail)
    return cl.ultimate / premium
