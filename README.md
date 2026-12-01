# Reserve Estimation for Long-Tail Liability

Chain ladder, Mack prediction error, Bornhuetter-Ferguson and an over-dispersed Poisson bootstrap, applied to real medical professional liability industry data (accident years 1988-1997, 34 carriers, CAS Loss Reserve Database).

## What it does

Estimates the reserve and gives an honest account of how wrong it could be.

Headline: chain ladder reserve 1,330,331 (USD 000s), Mack standard error 103,791 (CV 7.8%). The spread across defensible method choices is 715,547 — about 54% of the central estimate, larger than the Mack 95% statistical interval. Method risk is larger than parameter risk.

## Method

Volume-weighted chain ladder, Mack distribution-free prediction error split into process and parameter components, Bornhuetter-Ferguson, and ODP bootstrap with process simulation. Validated against Mack's published worked example and against the chainladder library.

## How to run it

```bash
pip install -r requirements.txt
python examples/run_analysis.py
pytest -q
```

## Full write-up

[reserving_model_documentation.pdf](docs/reserving_model_documentation.pdf) — methodology, results and validation. [method_risk_note.md](docs/method_risk_note.md) is a short note on why method choice moves the answer more than the statistical standard error.
