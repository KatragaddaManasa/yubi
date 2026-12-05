"""Tests for discount curves, demand elasticity, vectorized portfolio, and CLI."""

from datetime import date
import math
from pathlib import Path

import numpy as np
import pytest

from fixed_income.analytics import compute_risk_metrics, yield_to_maturity
from fixed_income.cli import run_pipeline
from fixed_income.conventions import DayCountConvention
from fixed_income.curves import DiscountCurve, price_from_discount_curve, solve_z_spread
from fixed_income.demand import estimate_demand_elasticity, student_t_ppf
from fixed_income.instruments import FixedRateBond, compile_instrument
from fixed_income.portfolio import VectorizedPortfolio


def test_discount_curve_interpolation_and_z_spread_roundtrip() -> None:
    settle = date(2026, 6, 15)
    curve = DiscountCurve.from_zero_rates(
        reference_date=settle,
        points=[(0.5, 0.04), (2.0, 0.05), (10.0, 0.055)],
    )
    # Extrapolation flat at ends
    assert curve.zero_rate(0.1) == pytest.approx(0.04)
    assert curve.zero_rate(15.0) == pytest.approx(0.055)

    # Log-linear DF check at midpoint t = 1.25 between 0.5 and 2.0
    ln_df_mid = 0.5 * (-0.04 * 0.5 + -0.05 * 2.0)
    assert math.log(curve.discount_factor(1.25)) == pytest.approx(ln_df_mid, abs=1e-12)

    bond = FixedRateBond(
        bond_id="CRV-1",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.055,
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    inst = compile_instrument(bond, settle)
    true_spread = 0.0125
    dirty_with_spread = price_from_discount_curve(inst, curve, z_spread=true_spread)
    clean_with_spread = dirty_with_spread - inst.accrued_interest
    solved = solve_z_spread(inst, curve, clean_with_spread, is_clean=True)
    assert solved == pytest.approx(true_spread, abs=1e-10)


def test_demand_elasticity_ols_and_student_t() -> None:
    # Known exact t(0.975, df=10) ~ 2.22813885196
    assert student_t_ppf(0.975, 10) == pytest.approx(2.22813885196, abs=1e-8)

    rng = np.random.default_rng(7)
    prices = np.linspace(95.0, 105.0, 40)
    true_e = -2.2
    quantities = np.exp(14.5 + true_e * np.log(prices) + rng.normal(0.0, 0.01, size=40))

    rep = estimate_demand_elasticity(prices, quantities)
    assert rep.elasticity == pytest.approx(true_e, abs=0.15)
    assert rep.ci_low < rep.elasticity < rep.ci_high < -1.0
    assert rep.is_elastic is True
    assert rep.price_cut_raises_revenue is True

    # Inelastic case (e = -0.35)
    quantities_inelastic = np.exp(6.0 - 0.35 * np.log(prices) + rng.normal(0.0, 0.005, size=40))
    rep_in = estimate_demand_elasticity(prices, quantities_inelastic)
    assert rep_in.is_elastic is False

    # Constant price must fail
    with pytest.raises(ValueError):
        estimate_demand_elasticity([100.0, 100.0, 100.0], [10.0, 11.0, 12.0])


def test_vectorized_portfolio_matches_scalar_and_handles_empty() -> None:
    empty_pf = VectorizedPortfolio.from_compiled([])
    assert empty_pf.dirty_prices(np.empty(0)).size == 0
    assert empty_pf.implied_yields(np.empty(0)).size == 0

    settle = date(2026, 6, 15)
    specs = [
        FixedRateBond("B1", date(2024, 5, 15), date(2031, 5, 15), 0.0525, frequency=2, day_count=DayCountConvention.ACT_ACT_ICMA),
        FixedRateBond("B2", date(2025, 1, 15), date(2032, 1, 15), 0.0, frequency=0, day_count=DayCountConvention.ACT_365F),
        FixedRateBond("B3", date(2026, 4, 20), date(2029, 11, 30), 0.0575, frequency=4, day_count=DayCountConvention.ACT_360),
        FixedRateBond("B4", date(2024, 2, 29), date(2034, 2, 28), 0.064, frequency=1, day_count=DayCountConvention.THIRTY_E_360),
    ]
    compiled = [compile_instrument(b, settle) for b in specs]
    pf = VectorizedPortfolio.from_compiled(compiled)

    yields = np.array([0.048, 0.052, 0.059, 0.061], dtype=np.float64)
    batch = pf.price_and_risk(yields)

    for i, (inst, y) in enumerate(zip(compiled, yields)):
        scalar = compute_risk_metrics(inst, float(y))
        assert batch.dirty_prices[i] == pytest.approx(scalar.dirty_price, abs=1e-12)
        assert batch.clean_prices[i] == pytest.approx(scalar.clean_price, abs=1e-12)
        assert batch.macaulay_durations[i] == pytest.approx(scalar.macaulay_duration, abs=1e-12)
        assert batch.modified_durations[i] == pytest.approx(scalar.modified_duration, abs=1e-12)
        assert batch.convexities[i] == pytest.approx(scalar.convexity, abs=1e-11)
        assert batch.dv01s[i] == pytest.approx(scalar.dv01, abs=1e-12)

    solved_batch = pf.implied_yields(batch.clean_prices, is_clean=True)
    solved_scalar = [yield_to_maturity(inst, float(c), is_clean=True) for inst, c in zip(compiled, batch.clean_prices)]
    assert np.allclose(solved_batch, solved_scalar, atol=1e-11)


def test_end_to_end_pipeline_deterministic(tmp_path: Path) -> None:
    input_path = Path("data/bonds.json")
    rep1, bench1 = run_pipeline(input_path, tmp_path / "run1", bench_n=200)
    rep2, _ = run_pipeline(input_path, tmp_path / "run2", bench_n=200)

    assert rep1["results_sha256_prefix"] == rep2["results_sha256_prefix"]
    assert rep1["batch_vs_scalar_max_yield_diff"] < 1e-11
    assert bench1["n_bonds"] == 200
    assert bench1["max_yield_roundtrip_error"] < 1e-10
    assert (tmp_path / "run1" / "valuation_report.json").exists()
    assert (tmp_path / "run1" / "benchmark_report.json").exists()
