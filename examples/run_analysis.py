"""
Full reserving analysis on the CAS Loss Reserve Database medical malpractice
industry triangle.

    python examples/run_analysis.py
    python examples/run_analysis.py --lob wkcomp --sims 20000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reserving import (  # noqa: E402
    bornhuetter_ferguson,
    calendar_year_residuals,
    chain_ladder,
    development_factors,
    implied_loss_ratios,
    load_industry_triangle,
    mack,
    odp_bootstrap,
    provenance,
)
from reserving.plots import (  # noqa: E402
    plot_bootstrap,
    plot_development,
    plot_reserve_uncertainty,
    plot_residuals,
    plot_sensitivity,
)

OUT = Path(__file__).resolve().parents[1] / "outputs"


def sensitivity_table(tri, premium, elr) -> pd.DataFrame:
    """
    Re-run the reserve under alternative defensible assumptions.

    None of these is wrong. The spread between them is the honest measure of
    method risk, and it is routinely larger than the statistical standard
    error - which is the single most important thing a reserving report can
    show a reader.
    """
    rows = [
        ("Chain ladder, volume-weighted (baseline)",
         chain_ladder(tri).total_reserve),
        ("Chain ladder, simple average LDFs",
         chain_ladder(tri, average="simple").total_reserve),
        ("Chain ladder, median LDFs",
         chain_ladder(tri, average="median").total_reserve),
        ("Chain ladder, latest 5 diagonals only",
         chain_ladder(tri, n_periods=5).total_reserve),
        ("Chain ladder, 1.02 tail factor",
         chain_ladder(tri, tail=1.02).total_reserve),
        ("Chain ladder, 1.05 tail factor",
         chain_ladder(tri, tail=1.05).total_reserve),
        (f"Bornhuetter-Ferguson, ELR {elr:.0%}",
         float(bornhuetter_ferguson(tri, premium, elr)["bf_reserve"].sum())),
        (f"Bornhuetter-Ferguson, ELR {elr - 0.10:.0%}",
         float(bornhuetter_ferguson(tri, premium, elr - 0.10)["bf_reserve"].sum())),
        (f"Bornhuetter-Ferguson, ELR {elr + 0.10:.0%}",
         float(bornhuetter_ferguson(tri, premium, elr + 0.10)["bf_reserve"].sum())),
    ]
    return pd.DataFrame(rows, columns=["scenario", "reserve"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lob", default="medmal")
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    tri, premium, raw = load_industry_triangle(args.lob)
    prov = provenance(args.lob)

    print("=" * 78)
    print(f"{prov['source']} | {prov['line_of_business']} | "
          f"{prov['n_carriers']} carriers | {prov['accident_years']}")
    print("=" * 78)
    print("\nCumulative paid loss triangle (USD 000s):")
    print(tri.to_frame().to_string(float_format=lambda v: f"{v:,.0f}"))

    # ---- development ----------------------------------------------------
    f = development_factors(tri)
    print("\nVolume-weighted age-to-age factors:")
    print("  " + "  ".join(f"{a}-{b}: {x:.4f}"
                           for a, b, x in zip(tri.development[:-1],
                                              tri.development[1:], f)))

    # ---- chain ladder + Mack --------------------------------------------
    cl = chain_ladder(tri)
    m = mack(tri)
    print("\nChain ladder with Mack prediction error:")
    print(m.to_frame().to_string(
        float_format=lambda v: f"{v:,.1f}" if abs(v) > 5 else f"{v:.3f}"))
    print(f"\nTotal reserve      {m.total_reserve:>14,.0f}")
    print(f"Mack standard error{m.total_se:>14,.0f}   (CV {m.total_cv:.1%})")

    # ---- Bornhuetter-Ferguson -------------------------------------------
    ilr = implied_loss_ratios(tri, premium)
    mature = ilr[:5]
    elr = float(np.mean(mature))
    print(f"\nA priori loss ratio from mature accident years (1988-92): {elr:.1%}")
    bf = bornhuetter_ferguson(tri, premium, elr)
    print(f"Bornhuetter-Ferguson total reserve: {bf['bf_reserve'].sum():,.0f}")

    # ---- residual diagnostics -------------------------------------------
    resid = calendar_year_residuals(tri)
    cal_means = resid.groupby("calendar")["residual"].mean()
    print("\nMean standardised residual by calendar year "
          "(assumption M1 - should be noise around zero):")
    print("  " + "  ".join(f"{int(c)}:{v:+.2f}" for c, v in cal_means.items()))

    # ---- bootstrap -------------------------------------------------------
    print(f"\nRunning ODP bootstrap, {args.sims:,} simulations ...")
    boot = odp_bootstrap(tri, n_sims=args.sims, seed=args.seed)
    boot_est = odp_bootstrap(tri, n_sims=args.sims, seed=args.seed,
                             include_process_error=False)
    pct = boot.percentiles()
    print(f"  dispersion phi = {boot.scale_phi:,.1f}")
    print(f"  bootstrap mean = {boot.mean:,.0f}   sd = {boot.std:,.0f} "
          f"(CV {boot.std / boot.mean:.1%})")
    print(f"  estimation error only: sd = {boot_est.std:,.0f}")
    print(pct.to_string(index=False, formatters={"reserve": lambda v: f"{v:,.0f}"}))

    # ---- sensitivity -----------------------------------------------------
    sens = sensitivity_table(tri, premium, elr)
    print("\nSensitivity:")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    spread = sens["reserve"].max() - sens["reserve"].min()
    print(f"\nMethod-risk spread {spread:,.0f} "
          f"({spread / m.total_reserve:.0%} of baseline) vs "
          f"Mack 1.96 SE band {2 * 1.96 * m.total_se:,.0f} "
          f"({2 * 1.96 * m.total_se / m.total_reserve:.0%})")

    # ---- figures ---------------------------------------------------------
    figs = {
        "development": plot_development(tri, prov, str(OUT / "01_development.png")),
        "residuals": plot_residuals(resid, prov, str(OUT / "02_residuals.png")),
        "uncertainty": plot_reserve_uncertainty(m, bf, prov, str(OUT / "03_reserve_uncertainty.png")),
        "bootstrap": plot_bootstrap(boot, m, prov, str(OUT / "04_bootstrap.png")),
        "sensitivity": plot_sensitivity(sens, prov, str(OUT / "05_sensitivity.png")),
    }

    # ---- persist ---------------------------------------------------------
    tri.to_frame().to_csv(OUT / "triangle.csv")
    m.to_frame().to_csv(OUT / "mack_results.csv")
    bf.to_csv(OUT / "bf_results.csv")
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    pct.to_csv(OUT / "bootstrap_percentiles.csv", index=False)
    resid.to_csv(OUT / "residuals.csv", index=False)

    summary = {
        "provenance": prov,
        "n_accident_years": int(tri.shape[0]),
        "latest_paid_total": float(np.nansum(tri.latest)),
        "development_factors": [round(float(x), 5) for x in f],
        "chain_ladder_reserve": round(m.total_reserve, 1),
        "mack_se": round(m.total_se, 1),
        "mack_cv": round(m.total_cv, 5),
        "a_priori_loss_ratio": round(elr, 5),
        "bf_reserve": round(float(bf["bf_reserve"].sum()), 1),
        "bootstrap": {
            "n_sims": boot.n_sims,
            "phi": round(boot.scale_phi, 2),
            "mean": round(boot.mean, 1),
            "sd": round(boot.std, 1),
            "sd_estimation_only": round(boot_est.std, 1),
            "percentiles": {str(r.percentile): round(r.reserve, 1)
                            for r in pct.itertuples()},
        },
        "sensitivity_spread": round(float(spread), 1),
        "figures": figs,
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {len(figs)} figures and 7 data files to {OUT}")


if __name__ == "__main__":
    main()
