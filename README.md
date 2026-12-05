# Fixed-Income Bond Pricing & Analytics Engine

Deterministic fixed-income valuation engine in Python and NumPy supporting day-count conventions, business-day holiday calendars, backward coupon schedule generation (with EOM and short stubs), safeguarded YTM solving, rate sensitivities, zero-curve Z-spreads, RFQ demand elasticity estimation, and vectorized CSR portfolio repricing.

## Stack
- Python 3.11+
- NumPy (`numpy==2.5.4`)
- Pytest (`pytest==9.2.0`)
- Docker (`python:3.12-slim`)

## Project Structure
- `src/fixed_income/conventions.py` — `ACT/360`, `ACT/365F`, `30/360 US`, `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA`, plus `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` and `HolidayCalendar`.
- `src/fixed_income/schedule.py` — Backward schedule builder with EOM snapping and short first-stub detection.
- `src/fixed_income/instruments.py` — `FixedRateBond` term sheet and `compile_instrument` for settlement-date cash flows and accrued interest.
- `src/fixed_income/analytics.py` — Scalar pricing, safeguarded Newton-bisection YTM solver, Macaulay/modified duration, convexity, and DV01.
- `src/fixed_income/curves.py` — `DiscountCurve` (log-linear DF interpolation, flat-zero extrapolation) and `solve_z_spread`.
- `src/fixed_income/demand.py` — Log-log OLS demand elasticity estimator with exact Student-t 95% confidence intervals.
- `src/fixed_income/portfolio.py` — `VectorizedPortfolio` using packed flat CSR arrays and `np.add.reduceat`.
- `src/fixed_income/cli.py` — End-to-end sample valuation + benchmark runner outputting `outputs/valuation_report.json` and `outputs/benchmark_report.json`.

## Quick Start

```bash
# Run locally (requires PYTHONPATH=src)
make run-local

# Run tests
make test

# Build & run in Docker
make run
```
