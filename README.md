# Reserve Estimation for Long-Tail Liability

Chain ladder, Mack prediction error, Bornhuetter-Ferguson and an
over-dispersed Poisson bootstrap, implemented from the source papers and
applied to real medical professional liability industry data.

The point of this repository is not that a reserve can be calculated. It is
that the reserve is accompanied by an honest account of how wrong it could
be, and that every method in it has been checked against a published result
rather than trusted.

---

## Headline result

Industry medical malpractice, accident years 1988-1997, 34 carriers.

| Quantity | Value (USD 000s) |
|---|---|
| Latest cumulative paid | 2,084,334 |
| Chain ladder reserve | 1,330,331 |
| Mack standard error | 103,791 (CV 7.8%) |
| Bootstrap 75th percentile | 1,414,487 |
| Bootstrap 99.5th percentile | 1,680,406 |
| Bornhuetter-Ferguson reserve (ELR 66%) | 925,349 |

**The finding that matters:** the spread across defensible method choices is
**715,547** — about **54%** of the central estimate — while the Mack 95%
statistical interval spans **407,000**, about 31%.

Method risk is larger than parameter risk. A reserve range quoted from the
Mack standard error alone understates the real uncertainty by roughly half,
because it holds fixed the very choices — volume versus simple averages, the
tail factor, chain ladder versus BF — that move the answer most.

---

## Data

**CAS Loss Reserve Database** (Meyers & Shi), built from NAIC Schedule P
filings. Distributed offline with the `chainladder` package, so the whole
analysis is reproducible with no network access and no proprietary data.

- Line: medical malpractice, occurrence
- 34 carriers, aggregated to an industry triangle
- Accident years 1988-1997, ten development periods
- Net cumulative paid loss and net earned premium, USD thousands

Aggregating across carriers is deliberate. Single-company triangles in this
database are small enough that one large claim dominates a development
factor. The cost of aggregating is that a genuine shift in mix between
carriers becomes invisible, which is recorded as a limitation rather than
resolved.

---

## What is implemented

| Method | Source | Module |
|---|---|---|
| Volume-weighted chain ladder, with simple/median/n-period variants | standard | `core.py` |
| Mack distribution-free prediction error, split into process and parameter components | Mack (1993) | `mack.py` |
| Calendar-year residual diagnostics | Mack (1994) | `mack.py` |
| Bornhuetter-Ferguson | Bornhuetter & Ferguson (1972) | `core.py` |
| ODP bootstrap with process simulation | England & Verrall (1999, 2002) | `bootstrap.py` |

No reserving library is called anywhere in `src/`. The `chainladder` package
appears only as a data source and as an independent check in the tests.

---

## Validation

`pytest -q` — 10 tests.

1. **Mack's published worked example.** The GenIns triangle from Mack (1993)
   reproduces the published reserve of 18,680,856 and standard error of
   2,447,095 to within 0.5%.
2. **Agreement with the reference library.** On the medmal triangle, reserves
   agree to 1e-8 and Mack standard errors to 1e-6 — *once the library is
   configured to use Mack's own tail-variance rule.* Its default,
   `sigma_interpolation="log-linear"`, is a different estimator and gives a
   total standard error about 1.9% lower, with the discrepancy concentrated
   almost entirely in the oldest accident years, whose prediction error
   depends only on the final extrapolated sigma. This is documented rather
   than reconciled away, because it is a real modelling choice.
3. **Internal consistency.** Squaring the triangle leaves observed values
   untouched; development factors decay monotonically to 1; the bootstrap
   mean converges on the chain ladder point estimate within Monte Carlo
   error; disabling process error demonstrably narrows the distribution.

---

## Assumptions and limitations

Stated explicitly because the reserve is only as good as these.

- **Volume weighting** is the default because it is the estimator under which
  Mack's variance formulae are derived. Simple and median averages are
  provided and move the answer by 2-3%.
- **No tail factor in the baseline.** Medical malpractice pays out well
  beyond 120 months, so the baseline almost certainly understates. Tails of
  1.02 and 1.05 are shown in the sensitivity analysis and add 5% and 13%.
- **Assumption (M3), independence of accident years, is false in practice.**
  Reserve strengthening, court decisions and social inflation hit every open
  accident year at once. Mack's interval therefore is a *floor* on
  uncertainty, not a full accounting.
- **Calendar-year residuals are not flat.** Accident years 1989 and 1992 show
  mean standardised residuals above +1.4, which is evidence against
  assumption (M1). The chain ladder has no parameter for a calendar-year
  effect, so this is visible in the diagnostics and unhandled by the model.
- **Paid data only.** No incurred triangle, so no paid-versus-incurred
  reconciliation and no Munich chain ladder.
- **1988-1997 experience.** These development patterns are historical and
  should not be applied to a current book without re-estimation.

---

## Running it

```bash
pip install -r requirements.txt
python examples/run_analysis.py                      # medmal, 10,000 sims
python examples/run_analysis.py --lob wkcomp --sims 20000
pytest -q
```

Outputs land in `outputs/`: five figures, six CSVs and a JSON run summary.

---

## Repository layout

```
src/reserving/
    core.py        triangle handling, development factors, chain ladder, BF
    mack.py        Mack prediction error and residual diagnostics
    bootstrap.py   ODP bootstrap with process simulation
    data.py        CAS Loss Reserve Database loader
    plots.py       figures
examples/
    run_analysis.py
tests/
    test_reserving.py
docs/
    reserving_report.pdf
```

---

## References

- Mack, T. (1993). Distribution-free calculation of the standard error of
  chain ladder reserve estimates. *ASTIN Bulletin* 23(2).
- Mack, T. (1994). Measuring the variability of chain ladder reserve
  estimates. *CAS Forum*.
- England, P. & Verrall, R. (2002). Stochastic claims reserving in general
  insurance. *British Actuarial Journal* 8(3).
- Bornhuetter, R. & Ferguson, R. (1972). The actuary and IBNR. *PCAS* 59.
- Meyers, G. & Shi, P. The CAS Loss Reserve Database.

## Further reading

`docs/method_risk_note.md` — a short note on why the spread across method
choices exceeds the statistical standard error, and what that means for how a
reserve range should be communicated.

## Licence

MIT.
