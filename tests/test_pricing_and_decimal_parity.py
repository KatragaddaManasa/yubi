"""Tests for scalar pricing, YTM solver, risk sensitivities, and 50-digit Decimal parity."""

from datetime import date, timedelta
from decimal import Decimal, getcontext
import random

import pytest

from fixed_income.analytics import (
    clean_price,
    compute_risk_metrics,
    convexity,
    dirty_price,
    dv01,
    macaulay_duration,
    modified_duration,
    yield_to_maturity,
)
from fixed_income.conventions import BusinessDayRule, DayCountConvention
from fixed_income.instruments import FixedRateBond, compile_instrument


@pytest.mark.parametrize("dc", list(DayCountConvention))
def test_par_price_on_coupon_date_all_conventions(dc: DayCountConvention) -> None:
    bond = FixedRateBond(
        bond_id=f"PAR-{dc.name}",
        issue_date=date(2024, 5, 15),
        maturity_date=date(2030, 5, 15),
        coupon_rate=0.055,
        face_value=100.0,
        frequency=2,
        day_count=dc,
    )
    # Settle directly on a regular coupon date
    inst = compile_instrument(bond, date(2026, 5, 15))
    assert inst.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert clean_price(inst, 0.055) == pytest.approx(100.0, abs=1e-11)
    assert dirty_price(inst, 0.055) == pytest.approx(100.0, abs=1e-11)


def test_price_yield_monotonicity_and_convexity() -> None:
    bond = FixedRateBond(
        bond_id="MONO-1",
        issue_date=date(2023, 3, 1),
        maturity_date=date(2033, 3, 1),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    inst = compile_instrument(bond, date(2026, 6, 15))
    yields = [-0.20, 0.0, 0.03, 0.06, 0.10, 0.25]
    prices = [dirty_price(inst, y) for y in yields]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    # Strict convexity check via midpoint Jensen inequality
    y_a, y_b = 0.02, 0.08
    p_mid = dirty_price(inst, 0.5 * (y_a + y_b))
    assert p_mid < 0.5 * (dirty_price(inst, y_a) + dirty_price(inst, y_b))


def test_finite_difference_sensitivities_and_macaulay_relation() -> None:
    bond = FixedRateBond(
        bond_id="RISK-1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        coupon_rate=0.0525,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    inst = compile_instrument(bond, date(2026, 4, 10))
    y = 0.049
    metrics = compute_risk_metrics(inst, y)

    eps = 1e-6
    p_up = dirty_price(inst, y + eps)
    p_dn = dirty_price(inst, y - eps)
    fd_mod_dur = -(p_up - p_dn) / (2 * eps * metrics.dirty_price)
    fd_convexity = (p_up - 2 * metrics.dirty_price + p_dn) / (eps * eps * metrics.dirty_price)
    fd_dv01 = -(dirty_price(inst, y + 0.0001) - dirty_price(inst, y - 0.0001)) / 2.0

    assert metrics.modified_duration == pytest.approx(fd_mod_dur, rel=1e-7)
    assert metrics.convexity == pytest.approx(fd_convexity, rel=1e-5)
    assert metrics.dv01 == pytest.approx(fd_dv01, rel=1e-5)
    assert macaulay_duration(inst, y) == pytest.approx(
        modified_duration(inst, y) * (1.0 + y / inst.compounding_frequency), rel=1e-12
    )
    assert convexity(inst, y) == pytest.approx(metrics.convexity)
    assert dv01(inst, y) == pytest.approx(metrics.dv01)


def test_random_bonds_roundtrip_and_decimal_parity() -> None:
    getcontext().prec = 50
    rng = random.Random(2026)
    conventions = list(DayCountConvention)
    freqs = [0, 1, 2, 4, 12]

    for i in range(150):
        freq = rng.choice(freqs)
        dc = rng.choice(conventions)
        issue = date(2022 + rng.randint(0, 3), rng.randint(1, 12), rng.randint(1, 28))
        mat = issue + timedelta(days=rng.randint(400, 3650))
        settle = issue + timedelta(days=rng.randint(0, (mat - issue).days - 30))
        coupon = 0.0 if freq == 0 else round(rng.uniform(0.01, 0.09), 4)
        y = rng.uniform(-0.35, 0.18)

        bond = FixedRateBond(
            bond_id=f"RND-{i}",
            issue_date=issue,
            maturity_date=mat,
            coupon_rate=coupon,
            face_value=100.0,
            frequency=freq,
            day_count=dc,
            business_day_rule=BusinessDayRule.MODIFIED_FOLLOWING,
        )
        inst = compile_instrument(bond, settle)
        p_clean = clean_price(inst, y)
        y_rec = yield_to_maturity(inst, p_clean, is_clean=True)
        assert y_rec == pytest.approx(y, abs=1e-10)

        # 50-digit Decimal reference dirty price
        f_dec = Decimal(inst.compounding_frequency)
        base_dec = Decimal("1") + Decimal(repr(y)) / f_dec
        p_dec = Decimal("0")
        for amt, t_per in zip(inst.amounts, inst.period_times):
            p_dec += Decimal(repr(amt)) * (base_dec ** (-Decimal(repr(t_per))))
        assert float(p_dec) == pytest.approx(dirty_price(inst, y), abs=1e-10)


def test_edge_cases_and_invalid_inputs() -> None:
    bond = FixedRateBond(
        bond_id="EDGE-1",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=0.05,
        frequency=2,
    )
    with pytest.raises(ValueError):
        compile_instrument(bond, date(2025, 1, 14))
    with pytest.raises(ValueError):
        compile_instrument(bond, date(2030, 1, 15))

    inst = compile_instrument(bond, date(2026, 6, 15))
    with pytest.raises(ValueError):
        dirty_price(inst, -0.55)
    with pytest.raises(ValueError):
        yield_to_maturity(inst, 0.0, is_clean=False)
    with pytest.raises(ValueError):
        yield_to_maturity(inst, 1e6, is_clean=True)
