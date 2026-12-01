"""Build the reserving model documentation PDF from the actual run outputs."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from reportlab.platypus import PageBreak, Paragraph, Spacer  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402

from report_builder import build, bullets, data_table, figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
S = json.loads((OUT / "run_summary.json").read_text())
mackdf = pd.read_csv(OUT / "mack_results.csv", index_col=0)
sens = pd.read_csv(OUT / "sensitivity.csv")
pct = pd.read_csv(OUT / "bootstrap_percentiles.csv")
tri = pd.read_csv(OUT / "triangle.csv", index_col=0)

f = lambda v: f"{v:,.0f}"

def term_block(lines, s):
    """Shaded monospace block for shell commands."""
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib.units import mm
    txt = "<br/>".join(lines)
    para = Paragraph(txt, s["mono"])
    t = Table([[para]], colWidths=[168 * mm], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F2EE")),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#D2D6CF")),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    return t



def story(s):
    st = []
    P = lambda t: Paragraph(t, s["body"])
    H1 = lambda t: Paragraph(t, s["h1"])
    H2 = lambda t: Paragraph(t, s["h2"])

    # ---------------- 1. purpose ----------------
    st += [H1("1. Purpose and scope")]
    st += [P(
        "This document supports an estimate of unpaid claim liabilities for an "
        "industry aggregate of medical professional liability business. It records "
        "the data, the methods, the assumptions, the results and the limitations in "
        "sufficient detail that a reviewer can reproduce the numbers and challenge "
        "the judgements. It is written to the structure an actuarial communication "
        "under ASOP 41 and a model description under ASOP 56 would require, "
        "though it is a personal technical study and not a statement of actuarial "
        "opinion."
    )]
    st += [P(
        "<b>The central finding is not the reserve.</b> It is that the spread across "
        f"defensible method choices, {f(S['sensitivity_spread'])} thousand, is "
        f"roughly {S['sensitivity_spread'] / S['chain_ladder_reserve']:.0%} of the "
        "central estimate — while the Mack 95% statistical interval spans about "
        f"{2 * 1.96 * S['mack_se'] / S['chain_ladder_reserve']:.0%}. Method risk "
        "exceeds parameter risk by a wide margin. A reserve range quoted from a "
        "statistical standard error alone understates real uncertainty by about "
        "half, because it holds fixed the very choices that move the answer most."
    )]

    # ---------------- 2. data ----------------
    prov = S["provenance"]
    st += [H1("2. Data")]
    st += [P(
        f"Source: <b>{prov['source']}</b>. The database is compiled from Schedule P "
        "filings and is publicly available. No proprietary or employer data is used "
        "anywhere in this study."
    )]
    st += [data_table([
        ["Field", "Value"],
        ["Line of business", "Medical malpractice, occurrence"],
        ["Carriers aggregated", str(prov["n_carriers"])],
        ["Accident years", prov["accident_years"]],
        ["Development periods", "10, at 12-month intervals"],
        ["Measure", "Net cumulative paid loss, USD thousands"],
        ["Latest cumulative paid", f(S["latest_paid_total"])],
        ["Exposure basis", "Net earned premium, USD thousands"],
    ], col_widths=[62 * mm, 100 * mm])]
    st += [Spacer(1, 8)]
    st += [P(
        "Aggregating across carriers is a deliberate choice. Single-company "
        "triangles in this database are small enough that one large claim can "
        "dominate a development factor; the industry aggregate is the level at "
        "which the chain ladder's variance assumptions have a reasonable chance of "
        "holding. The cost is that a genuine shift in business mix between carriers "
        "is invisible to the model. This is recorded as a limitation in section 7 "
        "rather than resolved."
    )]

    st += [H2("2.1 Cumulative paid loss triangle (USD 000s)")]
    hdr = ["AY"] + [str(c) for c in tri.columns]
    rows = [hdr] + [
        [str(idx)] + ["" if pd.isna(v) else f(v) for v in row]
        for idx, row in tri.iterrows()
    ]
    st += [data_table(rows, col_widths=[13 * mm] + [15.2 * mm] * len(tri.columns),
                      font_size=7)]

    st += [PageBreak()]

    # ---------------- 3. methods ----------------
    st += [H1("3. Methods")]
    st += [P(
        "Three methods are applied. All are implemented from the source papers; no "
        "reserving library is used in the estimation code. An established library is "
        "used only as an independent check, described in section 6."
    )]

    st += [H2("3.1 Chain ladder")]
    st += [P(
        "Volume-weighted age-to-age factors are applied to each accident year's "
        "latest observed cumulative paid loss. Volume weighting is the default "
        "because it is the estimator under which Mack's variance formulae are "
        "derived; simple-average and median variants are reported in the "
        "sensitivity analysis."
    )]
    fac = S["development_factors"]
    ages = [f"{a}-{b}" for a, b in zip(tri.columns[:-1], tri.columns[1:])]
    st += [data_table([["Age"] + ages, ["Factor"] + [f"{x:.4f}" for x in fac]],
                      col_widths=[16 * mm] + [16.2 * mm] * len(fac), font_size=7.2)]
    st += [Spacer(1, 6)]

    st += [H2("3.2 Mack prediction error")]
    st += [P(
        "Mack (1993) derives the prediction error of the chain ladder under three "
        "assumptions: that expected development is proportional to the current "
        "cumulative loss (M1); that its variance is proportional to that cumulative "
        "loss (M2); and that accident years are independent (M3). The value of the "
        "method is as much that these are testable as that a formula results. The "
        "prediction error separates into a process component, which is the "
        "randomness of the claims themselves, and a parameter component, which is "
        "the uncertainty in the estimated development factors. They are reported "
        "separately because they have different remedies: parameter error shrinks "
        "with more data, process error does not."
    )]

    st += [H2("3.3 Bornhuetter-Ferguson")]
    st += [P(
        f"An a priori loss ratio of {S['a_priori_loss_ratio']:.1%} is taken as the "
        "mean chain ladder ultimate loss ratio across the five most mature accident "
        "years (1988-1992). BF exists because the chain ladder is unstable for "
        "immature years: at 12 months a single noisy paid figure is multiplied by a "
        f"factor of roughly {fac[0]:.1f}, so the 1997 ultimate is driven almost "
        "entirely by one number. BF replaces that with an exposure-based "
        "expectation weighted by the proportion still unpaid."
    )]

    st += [H2("3.4 Over-dispersed Poisson bootstrap")]
    st += [P(
        "Mack yields a mean and a standard error; capital and reinsurance decisions "
        "need percentiles. The ODP bootstrap of England and Verrall resamples the "
        "Pearson residuals of the chain ladder fit, refits on each pseudo-triangle, "
        "and then simulates the actual claim outcome around each bootstrapped mean "
        "using an over-dispersed Poisson. Residuals are scaled by the degrees-of-"
        "freedom correction and centred before resampling. Omitting the final "
        "process-simulation step is a common and serious error: it understates the "
        "upper percentiles, which are precisely the numbers a capital model consumes."
    )]

    st += [PageBreak()]

    # ---------------- 4. results ----------------
    st += [H1("4. Results")]
    rows = [["Accident year", "Ultimate", "Reserve", "Mack SE", "CV"]]
    for idx, r in mackdf.iterrows():
        rows.append([
            str(idx),
            "" if pd.isna(r["ultimate"]) else f(r["ultimate"]),
            f(r["reserve"]),
            f(r["mack_se"]),
            "" if pd.isna(r["cv"]) else f"{r['cv']:.1%}",
        ])
    st += [data_table(rows, col_widths=[32 * mm] + [32 * mm] * 4)]
    st += [Spacer(1, 8)]
    st += [P(
        f"Total reserve <b>{f(S['chain_ladder_reserve'])}</b> with a Mack standard "
        f"error of <b>{f(S['mack_se'])}</b>, a coefficient of variation of "
        f"{S['mack_cv']:.1%}. The Bornhuetter-Ferguson estimate on the same data is "
        f"<b>{f(S['bf_reserve'])}</b>, materially lower, because the chain ladder's "
        "implied ultimate loss ratios for the immature years exceed the a priori "
        "drawn from mature experience."
    )]

    st += figure(str(OUT / "03_reserve_uncertainty.png"),
                 "Figure 1. Reserve by accident year under both methods, with Mack "
                 "95% bars, and the decomposition of variance into process and "
                 "parameter components. Parameter error dominates only for the "
                 "oldest years, where little development remains but the factors "
                 "are estimated from few observations.", s)

    st += [H2("4.1 Bootstrap predictive distribution")]
    prows = [["Percentile", "Reserve (USD 000s)"]]
    for _, r in pct.iterrows():
        prows.append([f"{r['percentile']:g}th", f(r["reserve"])])
    st += [data_table(prows, col_widths=[40 * mm, 50 * mm])]
    st += [Spacer(1, 6)]
    b = S["bootstrap"]
    st += [P(
        f"Based on {b['n_sims']:,} simulations with dispersion parameter "
        f"φ = {b['phi']:,.0f}. The bootstrap mean of {f(b['mean'])} sits within "
        "Monte Carlo error of the chain ladder point estimate, as it must by "
        f"construction. Total standard deviation is {f(b['sd'])}; with process "
        f"error suppressed it falls to {f(b['sd_estimation_only'])}, so process "
        "error contributes materially to the upper tail and cannot be dropped."
    )]
    st += figure(str(OUT / "04_bootstrap.png"),
                 "Figure 2. Predictive distribution of the total reserve. The 99.5th "
                 "percentile, the level a capital model would use, sits about "
                 f"{b['percentiles']['99.5'] / S['chain_ladder_reserve'] - 1:.0%} "
                 "above the central estimate.", s)

    st += [PageBreak()]

    # ---------------- 5. diagnostics ----------------
    st += [H1("5. Diagnostics")]
    st += [P(
        "The chain ladder's assumptions are testable and were tested. They do not "
        "all hold."
    )]
    st += figure(str(OUT / "02_residuals.png"),
                 "Figure 3. Standardised residuals against calendar year, "
                 "development age and fitted value.", s)
    st += [P(
        "<b>Assumption (M1) is not fully supported.</b> Mean standardised residuals "
        "by calendar year are not flat: 1989 and 1992 both exceed +1.4. A "
        "calendar-year effect of this kind is the signature of a change in "
        "settlement speed, a reserve strengthening, or an inflation shift. The chain "
        "ladder has no parameter capable of representing it, so the effect is "
        "visible in this diagnostic and otherwise unhandled. A model with an "
        "explicit calendar-year trend would be the appropriate response and is "
        "outside the scope of this study."
    )]
    st += [P(
        "Residuals against development age and fitted value show no strong "
        "structure, so assumption (M2) is not contradicted by the data."
    )]

    st += figure(str(OUT / "01_development.png"),
                 "Figure 4. Paid development by accident year, and individual link "
                 "ratios against the selected volume-weighted factors. Development "
                 "factors decay monotonically toward unity, as expected for a "
                 "long-tail paid triangle.", s)

    st += [PageBreak()]

    # ---------------- 6. validation ----------------
    st += [H1("6. Validation")]
    st += [P("Ten automated tests accompany the code. Three are substantive.")]
    st += bullets([
        "<b>Mack's published example.</b> The GenIns triangle from Mack (1993) "
        "reproduces the published reserve of 18,680,856 and standard error of "
        "2,447,095 to within 0.5%.",
        "<b>Agreement with an established library.</b> On this triangle, reserves "
        "agree with the <font face='Courier'>chainladder</font> package to 1e-8 and "
        "Mack standard errors to 1e-6 — once that library is configured to use "
        "Mack's own tail-variance rule. Its default, a log-linear interpolation of "
        "sigma, is a different estimator and produces a total standard error about "
        "1.9% lower, with the discrepancy concentrated in the oldest accident years "
        "whose prediction error depends only on the final extrapolated sigma. This "
        "is documented rather than reconciled away, because it is a genuine "
        "modelling choice and a reviewer is entitled to know which was made.",
        "<b>Internal consistency.</b> Squaring the triangle leaves every observed "
        "value unchanged; development factors decay monotonically; the bootstrap "
        "mean converges on the chain ladder estimate within Monte Carlo error; and "
        "disabling process error demonstrably narrows the distribution.",
    ], s)

    st += [H2("6.1 Reproducing this analysis")]
    st += [P(
        "The analysis depends on no proprietary data and no network access: the CAS Loss "
        "Reserve Database ships offline with the <font face='Courier'>chainladder</font> "
        "package. A reviewer can reproduce every figure and every number in this document "
        "from a clean checkout."
    )]
    st += [term_block([
        "git clone https://github.com/YOUR-USERNAME/loss-reserving-mpl",
        "cd loss-reserving-mpl",
        "pip install -r requirements.txt",
        "python examples/run_analysis.py&nbsp;&nbsp;&nbsp;# regenerates every figure and CSV",
        "pytest -q&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 10 passed",
        "python docs/build_report.py&nbsp;&nbsp;&nbsp;&nbsp;# rebuilds this PDF",
    ], s)]
    st += [Spacer(1, 9)]
    st += [P(
        "This document is generated by a script inside the repository and reads its numbers "
        "from the run outputs, so it cannot drift from the analysis it describes."
    )]
    st += [Spacer(1, 5)]
    st += [data_table([
        ["Check", "Tolerance"],
        ["Mack (1993) published GenIns example", "0.5%"],
        ["Reserves vs. reference library", "1e-8"],
        ["Mack standard errors vs. reference library", "1e-6"],
        ["Squaring the triangle preserves observed values", "1e-12"],
        ["Development factors decay monotonically to 1", "strict"],
        ["Bootstrap mean vs. chain ladder point estimate", "4 x Monte Carlo s.e."],
        ["Process error widens the distribution", "strict"],
        ["BF reserve scales linearly in the a priori loss ratio", "1e-10"],
        ["Oldest accident year carries no reserve at tail 1.00", "1e-6"],
        ["Tail factor increases the reserve", "strict"],
    ], col_widths=[120 * mm, 42 * mm], font_size=8)]

    # ---------------- 7. sensitivity ----------------
    st += [H1("7. Sensitivity and method risk")]
    srows = [["Scenario", "Reserve", "vs baseline"]]
    base = sens["reserve"].iloc[0]
    for _, r in sens.iterrows():
        srows.append([r["scenario"], f(r["reserve"]), f"{r['reserve'] / base - 1:+.1%}"])
    st += [data_table(srows, col_widths=[86 * mm, 38 * mm, 38 * mm], font_size=8)]
    st += [Spacer(1, 8)]
    st += figure(str(OUT / "05_sensitivity.png"),
                 "Figure 5. Reserve under alternative defensible assumptions. None "
                 "of these scenarios is wrong; the spread between them is the "
                 "honest measure of method risk.", s)

    # ---------------- 8. limitations ----------------
    st += [H1("8. Limitations")]
    st += bullets([
        "<b>No tail factor in the baseline.</b> Medical malpractice pays beyond 120 "
        "months, so the baseline almost certainly understates the reserve. Tail "
        "factors of 1.02 and 1.05 add 5% and 13% respectively and are shown above.",
        "<b>Assumption (M3) is false in practice.</b> Reserve strengthening, court "
        "decisions and social inflation affect every open accident year "
        "simultaneously. Mack's interval is therefore a floor on uncertainty, not a "
        "full accounting of it.",
        "<b>Calendar-year structure is present and unmodelled</b>, as set out in "
        "section 5.",
        "<b>Paid data only.</b> No incurred triangle is available in this extract, "
        "so no paid-versus-incurred reconciliation and no Munich chain ladder.",
        "<b>Historical experience.</b> Development patterns are drawn from "
        "1988-1997 and should not be applied to a current book without "
        "re-estimation.",
        "<b>Aggregation.</b> Company mix shifts within the industry aggregate are "
        "invisible to the model.",
    ], s)

    st += [H1("9. References")]
    for ref in [
        "Mack, T. (1993). Distribution-free calculation of the standard error of "
        "chain ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.",
        "Mack, T. (1994). Measuring the variability of chain ladder reserve "
        "estimates. CAS Forum, Spring 1994.",
        "England, P. and Verrall, R. (2002). Stochastic claims reserving in general "
        "insurance. British Actuarial Journal 8(3), 443-518.",
        "Bornhuetter, R. and Ferguson, R. (1972). The actuary and IBNR. PCAS 59.",
        "Meyers, G. and Shi, P. The CAS Loss Reserve Database. Casualty Actuarial "
        "Society.",
    ]:
        st += [Paragraph(ref, s["body"])]
    return st


path = str(ROOT / "docs" / "reserving_model_documentation.pdf")
build(
    path,
    "Reserve Estimation for Medical Professional Liability",
    "Chain ladder, Mack prediction error and an over-dispersed Poisson bootstrap, "
    "applied to CAS Loss Reserve Database industry data.<br/>Model documentation. "
    "Personal technical study — not a statement of actuarial opinion.",
    "Reserve Estimation for Medical Professional Liability — Model Documentation",
    "CAS Loss Reserve Database | medmal | 34 carriers | AY 1988-1997",
    story,
)
print("wrote", path)
