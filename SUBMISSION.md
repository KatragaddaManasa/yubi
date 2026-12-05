# Problem 1 – High-Precision Bond Pricing Engine

- **Candidate Name:** `katragadda manasa`
- **Institution:** `Vellore Institute of Technology, AP`
- **Roll Number:** `23BCE7864`
- **GitHub Repository Link:** `https://github.com/KatragaddaManasa/yubi.git`
- **Docker Hub Image:** `manasa4726/fixed-income-pricer:latest`
- **Target Commit Hash:** `17f88f3` (code frozen; later commits change only this file)

## 1. Problem Definition
Price fixed-rate and zero-coupon bonds deterministically and at high throughput from term sheets and market data, honoring day-count conventions, business-day calendars, coupon schedules (including EOM and short stubs), zero-curve Z-spread valuation, rate sensitivities, and RFQ demand elasticity estimation.

## 2. Solution Approach with Use Case
Desk workflow implemented in `src/fixed_income`:
1. Load term sheets, holiday calendar, zero-rate curve, market clean prices, and RFQ order-flow quotes (`data/bonds.json`).
2. Generate backward coupon schedules (`schedule.py`) and compile each instrument at the settlement date (`compile_instrument` in `instruments.py`) into accrued interest, period-space discount times, and cash flows.
3. Solve scalar YTM from quoted clean prices (`yield_to_maturity`), compute Macaulay/modified duration, convexity, and DV01 (`compute_risk_metrics`), and solve curve Z-spreads (`solve_z_spread`).
4. Pack compiled schedules into a flat CSR-style NumPy representation (`VectorizedPortfolio` in `portfolio.py`) for bulk tick repricing and vectorized implied-yield solving.
5. Fit a log-log OLS demand model (`estimate_demand_elasticity` in `demand.py`) with exact Student-t 95% confidence intervals to determine whether price cuts increase revenue.

Design trade-off: `float64` arithmetic is used for vectorized throughput and validated against a 50-digit `decimal.Decimal` reference in the test suite (`abs < 1e-10`), rather than running `Decimal` in the hot loop. Street-convention yield math uses unadjusted accrual dates, while adjusted business-day payment dates drive zero-curve discounting.

## 3. User Interface
CLI summary table printed by `python -m fixed_income`, plus deterministic JSON outputs written to `outputs/valuation_report.json` and `outputs/benchmark_report.json`. No GUI.

## 4. System Architecture & Technical Approach
- **Conventions & Schedules (`conventions.py`, `schedule.py`):** Supports `ACT/360`, `ACT/365F`, `30/360 US` (with February-end rules), `30E/360`, `ACT/ACT ISDA` (year-boundary split), and `ACT/ACT ICMA` (notional-period relative), alongside `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, and `PRECEDING` calendar rules. Backward generation from `maturity_date` preserves EOM rolls and detects short first stubs with notional reference periods.
- **Pricing & YTM Solver (`analytics.py`):** Street formula `P_dirty = sum CF_i * (1 + y/f)^-(w + i)` with `P_clean = P_dirty - accrued`. Zero-coupon instruments (`frequency=0`) use semi-annual bond-equivalent compounding (`f = 2`). `yield_to_maturity` uses bracketed safeguarded Newton-Raphson with bisection fallback on `y >= -0.50` (`1 + y/f > 0`).
- **Vectorized Batch Engine (`portfolio.py`):** Packs irregular cash-flow counts into contiguous `np.float64` / `np.int64` CSR-style arrays (`offsets`, `cf_bond_idx`, `cf_amounts`, `cf_times`) and aggregates with `np.add.reduceat`, yielding deterministic summation order and matching scalar yields to `4.30e-16`.
- **Zero Curve & Z-Spread (`curves.py`):** `DiscountCurve` performs log-linear discount-factor interpolation with flat zero-rate extrapolation and bisects for continuous `z_spread`.
- **Demand Elasticity (`demand.py`):** Log-log OLS (`ln q = intercept + e * ln p`) with pure-Python Student-t quantile (`student_t_ppf` via regularized incomplete beta continued fraction); flags `is_elastic = True` only when the entire 95% CI upper bound lies strictly below `-1.0`.

## 5. Invariants, Concurrency & Edge Conditions
- **Tested invariants (`22` tests in `tests/`):**
  - Clean and dirty price equal face value when `ytm == coupon_rate` on a coupon date across all 6 day-count conventions.
  - Strict monotonicity and convexity of dirty price in yield.
  - `yield_to_maturity` round-trip and 50-digit `decimal.Decimal` dirty-price parity (`< 1e-10`) across 150 seeded random bonds covering all 6 conventions, frequencies `{0, 1, 2, 4, 12}`, and yields down to `-35%`.
  - Modified duration, convexity, and DV01 verified against central finite differences; `macaulay_duration == modified_duration * (1 + y/f)`.
  - `VectorizedPortfolio` matches scalar outputs (`< 1e-11`) and handles empty portfolios cleanly.
  - Identical inputs produce identical `results_sha256_prefix` (`0d2398389adafe69`).
- **Edge conditions & immutability:** Validates settlement before issue or on/after maturity, yield domain `< -0.50`, non-positive or unattainable target prices, constant-price elasticity inputs, Feb-29/EOM rolls, month-end holiday rollbacks (`MODIFIED_FOLLOWING`), short first stubs, and zero-coupon schedules. Domain objects (`HolidayCalendar`, `FixedRateBond`, `CompiledInstrument`, `DiscountCurve`) are frozen dataclasses and pure functions, making concurrent reads lock-free.

## 6. Empirical Benchmarks
Environment: Windows (`Python 3.14.6`, `NumPy 2.5.4`), synthetic portfolio of `20,000` seeded bonds (`649,197` cash flows, mixed frequencies and day-count conventions) over `25` market ticks (`outputs/benchmark_report.json`):
- **Compile + pack time:** `5.5069 s` compile (`~275 µs/bond`), `0.0884 s` CSR packing
- **Reprice all `20,000` bonds:** `p50 = 13.37 ms`, `p95 = 17.201 ms` (`~1,495,853 bonds/s`)
- **Vectorized implied yield solve (`20,000` bonds):** `0.1351 s`, max round-trip error `6.44e-15`
- **Sample valuation (`data/bonds.json`, 6 bonds):** deterministic hash `0d2398389adafe69`, max batch vs scalar yield diff `4.30e-16`
- **Sample RFQ elasticity (`10` observations):** `e = -3.5054`, 95% CI `[-3.5790, -3.4318]`, `R^2 = 0.9993`, `is_elastic = true`

## 7. Trade-Off Analysis & Scalability Limits
- **CSR vs padded `(N, K)` matrix:** Packing cash flows into contiguous 1D arrays avoids wasted `pow` evaluations and memory bandwidth on mixed tenors and frequencies (`1` to `12` payments/year).
- **Bottlenecks at 10x+ scale (`200k+` bonds):** Pure-Python date arithmetic during `compile_instrument` (`~5.5 s` for `20k` bonds) and memory-bound `np.power` in repricing ticks.
- **Remediation path:** Cache compiled schedules by `(term_sheet_hash, settlement_date)`, shard compilation across worker processes, or move schedule compilation and the discounting kernel to Cython/Rust/Numba.

## 8. AI Assistance Audit Log
- **Tooling:** Built clean-room using Antigravity (Python 3.14 + NumPy + pytest), with all code, tests, and CLI benchmarks executed and verified locally.
- **Checks & safeguards verified during build:**
  - Enforced explicit `-0.50` yield floor and `1 + y/f > 0` domain validation in both scalar (`analytics.py`) and vectorized (`portfolio.py`) solvers so extreme prices raise clear `ValueError`s instead of overflowing `pow`.
  - Implemented pure-Python regularized incomplete beta (`demand.py`) for exact Student-t critical values without adding a SciPy dependency (`requirements.txt` stays minimal with `numpy==2.5.4` and `pytest==9.2.0`).
  - Verified all `22` unit, invariant, and 50-digit `Decimal` parity tests pass (`python -m pytest -v`) and confirmed deterministic CLI report outputs (`python -m fixed_income`).
