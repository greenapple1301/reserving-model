"""
Validation tests.

The reserving methods here are implemented from the papers, not wrapped from
a library. That is only worth doing if it is checked, so these tests pin the
implementation against three independent references:

    1. Mack (1993) Table 2 - the published RAA/GenIns worked example.
    2. The `chainladder` package, on the same triangle, configured to use
       Mack's own sigma extrapolation rather than its log-linear default.
    3. Internal consistency - the bootstrap mean must converge on the chain
       ladder point estimate, and BF must sit between the chain ladder and a
       pure exposure estimate.

Run with:  pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reserving import (  # noqa: E402
    Triangle,
    bornhuetter_ferguson,
    chain_ladder,
    development_factors,
    load_industry_triangle,
    mack,
    odp_bootstrap,
)


@pytest.fixture(scope="module")
def medmal():
    return load_industry_triangle("medmal")


# --------------------------------------------------------------------------
# 1. Mack's published example
# --------------------------------------------------------------------------
def test_genins_against_mack_1993():
    """
    GenIns triangle from Mack (1993). Published results:
        total reserve   = 18,680,856
        total Mack s.e. =  2,447,095
    Tolerance is 0.5% to absorb rounding in the published table.
    """
    import chainladder as cl_lib

    gi = cl_lib.load_sample("genins")
    df = gi.to_frame(origin_as_datetime=False)
    tri = Triangle.from_frame(df)

    m = mack(tri)
    assert m.total_reserve == pytest.approx(18_680_856, rel=5e-3)
    assert m.total_se == pytest.approx(2_447_095, rel=5e-3)


# --------------------------------------------------------------------------
# 2. Agreement with the reference library
# --------------------------------------------------------------------------
def test_matches_chainladder_library(medmal):
    """
    Exact agreement on reserves, and on Mack standard errors once the library
    is told to use Mack's original tail-variance rule.

    The library's default is `sigma_interpolation="log-linear"`, which is a
    defensible alternative but a different estimator. The discrepancy shows up
    almost entirely in the oldest accident years, whose prediction error
    depends only on the final, extrapolated sigma.
    """
    import chainladder as cl_lib

    tri, _, _ = medmal
    mine = mack(tri)

    sub = cl_lib.load_sample("clrd")
    sub = sub[sub["LOB"] == "medmal"].sum()["CumPaidLoss"]
    dev = cl_lib.Development(average="volume", sigma_interpolation="mack").fit_transform(sub)
    ref = cl_lib.MackChainladder().fit(dev)

    ref_reserve = ref.ibnr_.to_frame(origin_as_datetime=False).values.flatten()
    ref_se = ref.mack_std_err_.to_frame(origin_as_datetime=False).values[:, -1]
    ref_total_se = float(np.asarray(ref.total_mack_std_err_).ravel()[0])

    np.testing.assert_allclose(mine.reserve[1:], ref_reserve[1:], rtol=1e-8)
    np.testing.assert_allclose(mine.se_reserve[1:], ref_se[1:], rtol=1e-6)
    assert mine.total_se == pytest.approx(ref_total_se, rel=1e-6)


# --------------------------------------------------------------------------
# 3. Internal consistency
# --------------------------------------------------------------------------
def test_development_factors_are_decreasing(medmal):
    """Paid development on a long-tail line must decay monotonically to 1."""
    tri, _, _ = medmal
    f = development_factors(tri)
    assert np.all(f > 1.0)
    assert np.all(np.diff(f) < 0)


def test_chain_ladder_reproduces_latest_diagonal(medmal):
    """Squaring the triangle must not alter any observed value."""
    tri, _, _ = medmal
    cl = chain_ladder(tri)
    obs = ~np.isnan(tri.values)
    np.testing.assert_allclose(cl.full_triangle[obs], tri.values[obs], rtol=1e-12)


def test_oldest_year_has_no_reserve(medmal):
    """A fully developed accident year with a 1.0 tail carries no reserve."""
    tri, _, _ = medmal
    cl = chain_ladder(tri, tail=1.0)
    assert cl.reserve[0] == pytest.approx(0.0, abs=1e-6)


def test_tail_factor_increases_reserve(medmal):
    tri, _, _ = medmal
    assert chain_ladder(tri, tail=1.05).total_reserve > chain_ladder(tri).total_reserve


def test_bootstrap_mean_converges_to_point_estimate(medmal):
    """
    The ODP bootstrap is centred on the chain ladder estimate by construction,
    so its mean must land within Monte Carlo error of it.
    """
    tri, _, _ = medmal
    cl = chain_ladder(tri)
    boot = odp_bootstrap(tri, n_sims=4000, seed=7)
    mc_se = boot.std / np.sqrt(boot.n_sims)
    assert abs(boot.mean - cl.total_reserve) < 4 * mc_se


def test_process_error_widens_the_distribution(medmal):
    """
    Dropping process error must shrink the spread. If it does not, the
    over-dispersed Poisson step is not doing anything and the 99.5th
    percentile is understated.
    """
    tri, _, _ = medmal
    full = odp_bootstrap(tri, n_sims=3000, seed=11)
    est_only = odp_bootstrap(tri, n_sims=3000, seed=11, include_process_error=False)
    assert full.std > est_only.std


def test_bf_less_than_chain_ladder_when_experience_is_worse(medmal):
    """
    With an a priori loss ratio below the chain ladder's implied ultimate loss
    ratio, BF must produce the smaller reserve - it is credibility-weighting
    towards the a priori.
    """
    tri, premium, _ = medmal
    cl = chain_ladder(tri)
    implied = cl.ultimate / premium
    elr = float(np.mean(implied[:5]))
    bf = bornhuetter_ferguson(tri, premium, elr)
    assert bf["bf_reserve"].sum() < cl.total_reserve


def test_bf_scales_linearly_in_the_loss_ratio(medmal):
    tri, premium, _ = medmal
    a = bornhuetter_ferguson(tri, premium, 0.60)["bf_reserve"].sum()
    b = bornhuetter_ferguson(tri, premium, 0.90)["bf_reserve"].sum()
    assert b == pytest.approx(a * 0.90 / 0.60, rel=1e-10)
