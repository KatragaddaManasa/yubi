"""Coupon schedule generation with end-of-month and short-stub handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import IntEnum

from fixed_income.conventions import (
    BusinessDayRule,
    HolidayCalendar,
    adjust_business_day,
    days_in_month,
    is_last_day_of_month,
)


class Frequency(IntEnum):
    """Supported coupon payment frequencies per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual and payment period in a bond schedule."""

    index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool = False


def shift_months(anchor: date, months_delta: int, snap_eom: bool = False) -> date:
    """Shift a date by months_delta months, clamping or snapping to month-end."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months_delta
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    max_day = days_in_month(target_year, target_month)
    target_day = max_day if snap_eom else min(anchor.day, max_day)
    return date(target_year, target_month, target_day)


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int | Frequency,
    calendar: HolidayCalendar | None = None,
    business_day_rule: BusinessDayRule = BusinessDayRule.FOLLOWING,
    end_of_month: bool = True,
) -> tuple[CouponPeriod, ...]:
    """Build deterministic accrual and payment periods backward from maturity.

    Unadjusted dates govern accrual boundaries and street-convention discounting;
    adjusted dates govern actual cash-flow payment dates.
    """
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be strictly after issue_date.")

    freq_val = int(frequency)
    if freq_val not in (0, 1, 2, 4, 12):
        raise ValueError(f"Unsupported coupon frequency: {frequency}")

    cal = calendar if calendar is not None else HolidayCalendar()

    if freq_val == 0:
        pay_dt = adjust_business_day(maturity_date, business_day_rule, cal)
        return (
            CouponPeriod(
                index=0,
                accrual_start=issue_date,
                accrual_end=maturity_date,
                payment_date=pay_dt,
                ref_start=issue_date,
                ref_end=maturity_date,
                is_stub=False,
            ),
        )

    step_months = 12 // freq_val
    snap_eom = end_of_month and is_last_day_of_month(maturity_date)

    # Walk backward from maturity_date to avoid cumulative drift on short months.
    raw_boundaries: list[tuple[date, date, date, date, bool]] = []
    step_idx = 0
    cur_end = maturity_date

    while cur_end > issue_date:
        step_idx += 1
        notional_start = shift_months(maturity_date, -step_idx * step_months, snap_eom=snap_eom)
        if notional_start < issue_date:
            raw_boundaries.append((issue_date, cur_end, notional_start, cur_end, True))
            break
        raw_boundaries.append((notional_start, cur_end, notional_start, cur_end, False))
        cur_end = notional_start

    raw_boundaries.reverse()

    periods: list[CouponPeriod] = []
    for idx, (acc_start, acc_end, ref_start, ref_end, is_stub) in enumerate(raw_boundaries):
        pay_dt = adjust_business_day(acc_end, business_day_rule, cal)
        periods.append(
            CouponPeriod(
                index=idx,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_dt,
                ref_start=ref_start,
                ref_end=ref_end,
                is_stub=is_stub,
            )
        )

    return tuple(periods)
