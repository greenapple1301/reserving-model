"""
Over-dispersed Poisson bootstrap (England & Verrall, 1999/2002).

Mack gives a mean and a standard error. Capital and reinsurance decisions need
a distribution - specifically the 75th, 95th and 99.5th percentiles of the
reserve. The ODP bootstrap produces one by resampling the residuals of the
chain ladder fit and refitting the whole model on each pseudo-triangle.

Two sources of uncertainty are included and must not be confused:

    estimation error - from resampling residuals and refitting
    process error    - from simulating the actual claim outcome around the
                       bootstrapped mean, using an over-dispersed Poisson

Omitting the process step is a common and serious error: it understates the
99.5th percentile badly, which is exactly the number a capital model uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import Triangle, development_factors


@dataclass
class BootstrapResult:
    reserves: np.ndarray  # (n_sims,) total reserve across accident years
    by_origin: np.ndarray  # (n_sims, I)
    mean: float
    std: float
    scale_phi: float
    origin: np.ndarray
    n_sims: int

    def percentiles(self, qs=(50, 75, 90, 95, 99, 99.5)) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "percentile": list(qs),
                "reserve": [float(np.percentile(self.reserves, q)) for q in qs],
            }
        )

    def summary(self) -> pd.DataFrame:
        rows = []
        for j, o in enumerate(self.origin):
            r = self.by_origin[:, j]
            rows.append(
                {
                    "origin": o,
                    "mean": r.mean(),
                    "std": r.std(ddof=1),
                    "p75": np.percentile(r, 75),
                    "p95": np.percentile(r, 95),
                }
            )
        rows.append(
            {
                "origin": "Total",
                "mean": self.mean,
                "std": self.std,
                "p75": np.percentile(self.reserves, 75),
                "p95": np.percentile(self.reserves, 95),
            }
        )
        return pd.DataFrame(rows).set_index("origin")


def _fit_incrementals(tri_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Chain ladder fitted incrementals by back-fitting the observed triangle.

    The chain ladder is equivalent to a Poisson GLM with a row and a column
    effect. Rather than fitting the GLM, the fitted cumulative values are
    obtained by dividing the latest diagonal back down through the factors,
    which gives the same answer and is far faster inside a bootstrap loop.
    """
    v = tri_values
    I, K = v.shape
    tri = Triangle(v, np.arange(I), np.arange(K))
    f = development_factors(tri, average="volume")

    fitted_cum = np.full_like(v, np.nan)
    last_idx = np.array([np.flatnonzero(~np.isnan(r))[-1] for r in v])

    for i in range(I):
        d = last_idx[i]
        fitted_cum[i, d] = v[i, d]
        for k in range(d - 1, -1, -1):
            if f[k] > 0:
                fitted_cum[i, k] = fitted_cum[i, k + 1] / f[k]

    fitted_inc = np.diff(fitted_cum, axis=1, prepend=0.0)
    fitted_inc[:, 0] = fitted_cum[:, 0]
    fitted_inc[np.isnan(v)] = np.nan
    return fitted_inc, f


def odp_bootstrap(
    tri: Triangle,
    n_sims: int = 10_000,
    seed: int = 42,
    include_process_error: bool = True,
) -> BootstrapResult:
    """
    Bootstrap the reserve distribution.

    Steps, per England & Verrall:

    1. Fit the chain ladder; obtain fitted incrementals m(i,k).
    2. Form Pearson residuals r = (q - m) / sqrt(m), scaled by
       sqrt(n / (n - p)) to correct for the degrees of freedom consumed by
       the I + K - 1 fitted parameters.
    3. Resample residuals with replacement to build a pseudo-triangle
       q* = m + r* sqrt(m).
    4. Refit the chain ladder to the pseudo-triangle and project to ultimate.
    5. Replace each projected future incremental with a draw from an
       over-dispersed Poisson with that mean and dispersion phi.

    Step 5 is the process error. `include_process_error=False` isolates
    estimation error only, which is useful for showing how much of the total
    each contributes but must never be the number that is quoted.
    """
    rng = np.random.default_rng(seed)
    v = tri.values
    I, K = v.shape

    fitted_inc, _ = _fit_incrementals(v)
    actual_inc = tri.incremental()

    obs = ~np.isnan(actual_inc) & ~np.isnan(fitted_inc) & (fitted_inc > 0)
    n_obs = int(obs.sum())
    n_params = I + K - 1
    dof_adj = np.sqrt(n_obs / (n_obs - n_params))

    resid = np.zeros_like(actual_inc)
    resid[obs] = (actual_inc[obs] - fitted_inc[obs]) / np.sqrt(fitted_inc[obs])
    pool = resid[obs] * dof_adj
    pool = pool - pool.mean()  # centre so the bootstrap is unbiased

    phi = float(np.sum(resid[obs] ** 2) / (n_obs - n_params))

    last_idx = np.array([np.flatnonzero(~np.isnan(r))[-1] for r in v])
    sims = np.zeros((n_sims, I))

    for b in range(n_sims):
        # --- 3. pseudo-triangle -------------------------------------------
        draw = rng.choice(pool, size=n_obs, replace=True)
        pseudo_inc = np.full_like(actual_inc, np.nan)
        pseudo_inc[obs] = fitted_inc[obs] + draw * np.sqrt(fitted_inc[obs])
        pseudo_inc[obs] = np.maximum(pseudo_inc[obs], 0.0)

        pseudo_cum = np.full_like(v, np.nan)
        for i in range(I):
            d = last_idx[i]
            pseudo_cum[i, : d + 1] = np.cumsum(pseudo_inc[i, : d + 1])

        # --- 4. refit and project -----------------------------------------
        ptri = Triangle(pseudo_cum, tri.origin, tri.development)
        fb = development_factors(ptri, average="volume")
        if np.any(~np.isfinite(fb)) or np.any(fb <= 0):
            sims[b] = np.nan
            continue

        for i in range(I):
            d = last_idx[i]
            reserve_i = 0.0
            c = pseudo_cum[i, d]
            for k in range(d, K - 1):
                nxt = c * fb[k]
                mean_inc = nxt - c
                if include_process_error:
                    if mean_inc > 0 and phi > 0:
                        # ODP: variance = phi * mean, drawn as phi * Poisson
                        mean_inc = float(rng.poisson(mean_inc / phi) * phi)
                    else:
                        mean_inc = max(mean_inc, 0.0)
                reserve_i += mean_inc
                c = c + mean_inc
            sims[b, i] = reserve_i

    ok = ~np.isnan(sims).any(axis=1)
    sims = sims[ok]
    totals = sims.sum(axis=1)

    return BootstrapResult(
        reserves=totals,
        by_origin=sims,
        mean=float(totals.mean()),
        std=float(totals.std(ddof=1)),
        scale_phi=phi,
        origin=tri.origin,
        n_sims=int(sims.shape[0]),
    )
