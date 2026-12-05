"""Tests for day-count conventions, business-day adjustments, and schedules."""

from datetime import date

import pytest

from fixed_income.conventions import (
    BusinessDayRule,
    DayCountConvention,
    HolidayCalendar,
    adjust_business_day,
    year_fraction,
)
from fixed_income.schedule import Frequency, generate_schedule


def test_act_360_and_act_365f() -> None:
    d1, d2 = date(2026, 1, 1), date(2026, 7, 1)
    assert (d2 - d1).days == 181
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(181 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(181 / 365.0)


def test_thirty_360_us_february_end_rules() -> None:
    # Feb 28 (non-leap) to Mar 31 -> d1 becomes 30, d2 becomes 30 => 30 days
    assert year_fraction(date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_360_US) == pytest.approx(30 / 360.0)
    # Feb 29 (leap) to Feb 28 (non-leap) -> both Feb ends become 30 => 360 days
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US) == pytest.approx(1.0)
    # Jan 31 to Feb 28 (non-leap): d1=30, d2=28 => 28 days
    assert year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCountConvention.THIRTY_360_US) == pytest.approx(28 / 360.0)


def test_thirty_e_360_rules() -> None:
    assert year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_E_360) == pytest.approx(60 / 360.0)
    assert year_fraction(date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_E_360) == pytest.approx(32 / 360.0)


def test_act_act_isda_leap_split() -> None:
    # 2024 is leap (366), 2025 is non-leap (365)
    yf = year_fraction(date(2024, 7, 1), date(2025, 7, 1), DayCountConvention.ACT_ACT_ISDA)
    expected = (date(2025, 1, 1) - date(2024, 7, 1)).days / 366.0 + (
        date(2025, 7, 1) - date(2025, 1, 1)
    ).days / 365.0
    assert yf == pytest.approx(expected, rel=1e-12)


def test_act_act_icma_and_validation() -> None:
    ref_start, ref_end = date(2026, 5, 15), date(2026, 11, 15)
    yf = year_fraction(
        date(2026, 5, 15),
        date(2026, 8, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=2,
    )
    assert yf == pytest.approx(92 / (2 * 184))

    with pytest.raises(ValueError):
        year_fraction(date(2026, 5, 15), date(2026, 8, 15), DayCountConvention.ACT_ACT_ICMA)


def test_business_day_adjustments() -> None:
    # 2026-10-31 is Saturday. FOLLOWING -> Mon 2026-11-02; MODIFIED_FOLLOWING -> Fri 2026-10-30
    sat_month_end = date(2026, 10, 31)
    cal = HolidayCalendar.from_dates([date(2026, 10, 30)])

    assert adjust_business_day(sat_month_end, BusinessDayRule.UNADJUSTED, cal) == sat_month_end
    assert adjust_business_day(sat_month_end, BusinessDayRule.FOLLOWING, cal) == date(2026, 11, 2)
    assert adjust_business_day(sat_month_end, BusinessDayRule.PRECEDING, cal) == date(2026, 10, 29)
    assert adjust_business_day(sat_month_end, BusinessDayRule.MODIFIED_FOLLOWING, cal) == date(2026, 10, 29)


def test_schedule_eom_and_short_stub() -> None:
    periods = generate_schedule(
        issue_date=date(2026, 4, 20),
        maturity_date=date(2028, 2, 29),
        frequency=Frequency.SEMI_ANNUAL,
        end_of_month=True,
    )
    assert len(periods) == 4
    assert periods[0].is_stub is True
    assert periods[0].accrual_start == date(2026, 4, 20)
    assert periods[0].accrual_end == date(2026, 8, 31)
    assert periods[0].ref_start == date(2026, 2, 28)
    assert periods[1].accrual_end == date(2027, 2, 28)
    assert periods[2].accrual_end == date(2027, 8, 31)
    assert periods[3].accrual_end == date(2028, 2, 29)


def test_schedule_zero_coupon_and_invalid_dates() -> None:
    periods = generate_schedule(date(2025, 1, 15), date(2030, 1, 15), Frequency.ZERO)
    assert len(periods) == 1
    assert periods[0].accrual_start == date(2025, 1, 15)
    assert periods[0].accrual_end == date(2030, 1, 15)

    with pytest.raises(ValueError):
        generate_schedule(date(2030, 1, 15), date(2025, 1, 15), Frequency.SEMI_ANNUAL)
