"""
Mack's distribution-free standard error, from Mack (1993).

The chain ladder gives a point estimate and nothing else. Mack derived the
prediction error of that estimate under three assumptions - and the value of
the method is as much in the assumptions being testable as in the formula:

    (M1) E[C(i, k+1) | C(i,1)...C(i,k)] = f(k) * C(i,k)
    (M2) Var[C(i, k+1) | C(i,1)...C(i,k)] = sigma(k)^2 * C(i,k)
    (M3) accident years are independent

(M1) is testable by looking for calendar-year trends in the residuals.
(M2) is testable by regressing squared residuals against the level of C.
(M3) fails in practice whenever a reserve strengthening or a court decision
hits every open accident year at once - which is why the analytic interval
below is a floor on uncertainty, not a full accounting of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import Triangle, chain_ladder, development_factors


@dataclass
class MackResult:
    ultimate: np.ndarray
    reserve: np.ndarray
    se_reserve: np.ndarray
    total_reserve: float
    total_se: float
    sigma2: np.ndarray
    factors: np.ndarray
    process_se: np.ndarray
    parameter_se: np.ndarray
    origin: np.ndarray

    @property
    def cv(self) -> np.ndarray:
        """Coefficient of variation by accident year."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.reserve > 0, self.se_reserve / self.reserve, np.nan)

    @property
    def total_cv(self) -> float:
        return self.total_se / self.total_reserve

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "ultimate": self.ultimate,
                "reserve": self.reserve,
                "mack_se": self.se_reserve,
                "cv": self.cv,
                "process_se": self.process_se,
                "parameter_se": self.parameter_se,
            },
            index=self.origin,
        )
        df.loc["Total"] = [
            np.nan,
            self.total_reserve,
            self.total_se,
            self.total_cv,
            np.nan,
            np.nan,
        ]
        return df


def _sigma_squared(tri: Triangle, f: np.ndarray) -> np.ndarray:
    """
    Estimate sigma(k)^2 for each development period.

    The final period has only one observation, so its variance is not
    estimable. Mack's recommended extrapolation is used:

        sigma(K-1)^2 = min( sigma(K-2)^4 / sigma(K-3)^2,
                            min(sigma(K-3)^2, sigma(K-2)^2) )

    which assumes the variance keeps decaying at the rate already observed
    and never increases at the tail.
    """
    v = tri.values
    K = v.shape[1]
    sigma2 = np.full(K - 1, np.nan)

    for k in range(K - 1):
        num, den = v[:, k + 1], v[:, k]
        mask = ~np.isnan(num) & ~np.isnan(den) & (den > 0)
        n = int(mask.sum())
        if n < 2:
            continue
        ratios = num[mask] / den[mask]
        sigma2[k] = np.sum(den[mask] * (ratios - f[k]) ** 2) / (n - 1)

    if np.isnan(sigma2[-1]):
        if K >= 4 and sigma2[-3] > 0:
            sigma2[-1] = min(
                sigma2[-2] ** 2 / sigma2[-3], min(sigma2[-3], sigma2[-2])
            )
        elif K >= 3:
            sigma2[-1] = sigma2[-2]
        else:
            sigma2[-1] = 0.0
    return sigma2


def mack(tri: Triangle, tail: float = 1.0) -> MackResult:
    """
    Mack prediction error for the chain ladder reserve.

    For accident year i sitting at development index d(i):

        mse(Ult_i) = Ult_i^2 * SUM_k [ sigma(k)^2 / f(k)^2 ]
                                    * [ 1/Chat(i,k) + 1/S(k) ]

    where the sum runs over k = d(i) .. K-2, Chat is the squared triangle and
    S(k) is the column sum over accident years with an observation at k+1.
    The two bracketed terms separate cleanly:

        1/Chat(i,k)  -> process error   (the claims themselves are random)
        1/S(k)       -> parameter error (f(k) is estimated, not known)

    Reporting them separately matters. Process error shrinks only by writing
    more business; parameter error shrinks with more data. A reserve that is
    mostly parameter error is one where a longer history would genuinely help.
    """
    v = tri.values
    I, K = v.shape

    f = development_factors(tri, average="volume")
    sigma2 = _sigma_squared(tri, f)
    cl = chain_ladder(tri, average="volume", tail=tail)
    full = cl.full_triangle

    # S(k): column sums over the accident years used to estimate f(k)
    S = np.full(K - 1, np.nan)
    for k in range(K - 1):
        num, den = v[:, k + 1], v[:, k]
        mask = ~np.isnan(num) & ~np.isnan(den)
        S[k] = den[mask].sum()

    last_idx = tri.latest_age_index
    mse_proc = np.zeros(I)
    mse_param = np.zeros(I)

    for i in range(I):
        d = last_idx[i]
        if d >= K - 1:
            continue
        acc_p = 0.0
        acc_q = 0.0
        for k in range(d, K - 1):
            ratio = sigma2[k] / f[k] ** 2
            acc_p += ratio / full[i, k]
            acc_q += ratio / S[k]
        ult2 = cl.ultimate[i] ** 2
        mse_proc[i] = ult2 * acc_p
        mse_param[i] = ult2 * acc_q

    mse_i = mse_proc + mse_param
    se_i = np.sqrt(mse_i)

    # Total: accident years are independent in process error but share the
    # same estimated factors, so the parameter terms covary.
    total_mse = float(np.sum(mse_i))
    for i in range(I):
        d = last_idx[i]
        if d >= K - 1:
            continue
        cov_term = 0.0
        for k in range(d, K - 1):
            cov_term += (sigma2[k] / f[k] ** 2) / S[k]
        others = np.sum(cl.ultimate[i + 1 :])
        total_mse += 2.0 * cl.ultimate[i] * others * cov_term

    return MackResult(
        ultimate=cl.ultimate,
        reserve=cl.reserve,
        se_reserve=se_i,
        total_reserve=float(np.sum(cl.reserve)),
        total_se=float(np.sqrt(total_mse)),
        sigma2=sigma2,
        factors=f,
        process_se=np.sqrt(mse_proc),
        parameter_se=np.sqrt(mse_param),
        origin=tri.origin,
    )


def calendar_year_residuals(tri: Triangle) -> pd.DataFrame:
    """
    Standardised residuals by calendar year - the test of assumption (M1).

    A calendar-year diagonal that is systematically positive or negative is
    the signature of an inflation shift, a reserve strengthening, or a change
    in claim settlement speed. The chain ladder has no parameter for that, so
    it shows up here or not at all.
    """
    v = tri.values
    I, K = v.shape
    f = development_factors(tri, average="volume")
    sigma2 = _sigma_squared(tri, f)

    rows = []
    for i in range(I):
        for k in range(K - 1):
            if np.isnan(v[i, k]) or np.isnan(v[i, k + 1]):
                continue
            if sigma2[k] <= 0:
                continue
            resid = (v[i, k + 1] / v[i, k] - f[k]) * np.sqrt(v[i, k] / sigma2[k])
            rows.append(
                {
                    "origin": tri.origin[i],
                    "dev": tri.development[k],
                    "calendar": int(tri.origin[i]) + k + 1,
                    "residual": resid,
                    "fitted": v[i, k] * f[k],
                }
            )
    return pd.DataFrame(rows)
