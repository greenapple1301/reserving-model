# The standard error is the smaller number

*A note on method risk in reserving.*

Ask an actuary how uncertain a reserve is and you will usually get a standard
error. It is the wrong answer, or at least the smaller half of one. Running an
industry medical malpractice triangle through the standard machinery, the
statistical uncertainty came to roughly 31% of the central estimate. The spread
across method choices that were all perfectly defensible came to 54%.

The chain ladder produces a point estimate and nothing else. Mack's 1993 paper
fixed that, deriving a prediction error under three assumptions about how losses
develop. It is a genuinely elegant result, and its real contribution is not the
formula but the fact that the assumptions behind it can be tested. Run the
diagnostics on real data and you find out whether the model you are using
describes the losses you have.

On this triangle, it partly did not. Standardised residuals by calendar year
should be noise around zero. Two years came in above +1.4 — the signature of a
shift in settlement speed, a reserve strengthening, or a burst of inflation. The
chain ladder has no parameter capable of representing a calendar-year effect. So
the model cannot absorb what the diagnostic just found, and the honest response
is to report it rather than to quietly widen the interval until the problem is
covered.

## Where the uncertainty actually lives

Mack's standard error answers a narrow question: given this method, these
assumptions, and this data, how much would the estimate move if the claims had
fallen differently? It holds fixed the things a reserving actuary actually
chooses. Volume-weighted or simple-average development factors. All ten
diagonals or the most recent five. A tail factor of 1.00, 1.02 or 1.05. Chain
ladder, or Bornhuetter-Ferguson with an a priori loss ratio drawn from mature
years.

None of those choices is wrong. Each has a defence a reviewer would accept.
Together they moved the reserve by 715 million on a base of 1.33 billion. A tail
factor alone — the single assumption most often set by convention rather than
analysis — added 13% at 1.05, which is most of the way to the entire 95%
statistical interval, from one number nobody estimated.

> Quoting a statistical standard error as though it were the uncertainty in a
> reserve understates the real range by about half, because it holds fixed
> exactly the choices that move the answer most.

## What follows from it

The practical conclusion is not that stochastic reserving is pointless. The
bootstrap distribution is what a capital model needs, and the split between
process and parameter error tells you something useful: parameter error shrinks
if you can get more data, process error does not. That distinction should change
what you do next.

The conclusion is about how the number gets communicated. A reserve range
presented as a confidence interval invites the reader to believe the range is
the uncertainty. It is not. It is the uncertainty conditional on a set of
judgements that were made, often by convention, and that a different actuary
would have made differently. The sensitivity table belongs next to the interval,
not in an appendix — and if only one of them can be shown, the sensitivity table
is the more honest.

This is the part of actuarial work I find most interesting, and it is not really
a modelling problem. The mathematics of Mack's derivation is settled. What is
not settled is whether the person reading the number understands which parts of
it were estimated and which were chosen. That is a writing problem, and it is
usually solved badly.

---

Figures and full results: `outputs/`. Method, diagnostics and limitations:
`docs/reserving_model_documentation.pdf`.
