"""Day-count conventions and business-day adjustment rules."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class DayCountConvention(str, Enum):
    """Standard fixed-income day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


class BusinessDayRule(str, Enum):
    """Business-day roll conventions for payment dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def is_last_day_of_month(dt: date) -> bool:
    """Return True if dt is the final calendar day of its month."""
    return dt.day == calendar.monthrange(dt.year, dt.month)[1]


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in (year, month)."""
    return calendar.monthrange(year, month)[1]


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar with weekend and holiday exclusions."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    @classmethod
    def from_dates(cls, dates: list[date] | set[date] | tuple[date, ...]) -> HolidayCalendar:
        """Construct a calendar from a collection of holiday dates."""
        return cls(holidays=frozenset(dates))

    def is_business_day(self, dt: date) -> bool:
        """Return True when dt is neither a weekend nor a listed holiday."""
        return dt.weekday() not in self.weekend_days and dt not in self.holidays

    def adjust(self, dt: date, rule: BusinessDayRule) -> date:
        """Adjust dt according to the specified business-day convention."""
        return adjust_business_day(dt, rule, self)


def adjust_business_day(
    dt: date,
    rule: BusinessDayRule,
    cal: HolidayCalendar | None = None,
) -> date:
    """Shift dt to a valid business day using the given convention."""
    active_cal = cal if cal is not None else HolidayCalendar()
    if rule == BusinessDayRule.UNADJUSTED or active_cal.is_business_day(dt):
        return dt

    if rule == BusinessDayRule.FOLLOWING:
        cursor = dt
        while not active_cal.is_business_day(cursor):
            cursor += timedelta(days=1)
        return cursor

    if rule == BusinessDayRule.PRECEDING:
        cursor = dt
        while not active_cal.is_business_day(cursor):
            cursor -= timedelta(days=1)
        return cursor

    if rule == BusinessDayRule.MODIFIED_FOLLOWING:
        cursor = dt
        while not active_cal.is_business_day(cursor):
            cursor += timedelta(days=1)
        if cursor.month != dt.month:
            cursor = dt
            while not active_cal.is_business_day(cursor):
                cursor -= timedelta(days=1)
        return cursor

    raise ValueError(f"Unsupported business-day rule: {rule}")


def _thirty_360_us_days(start: date, end: date) -> int:
    """Compute numerator day count under US 30/360 (Bond Basis)."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    start_feb_end = m1 == 2 and is_last_day_of_month(start)
    end_feb_end = m2 == 2 and is_last_day_of_month(end)

    if start_feb_end and end_feb_end:
        d2 = 30
    if start_feb_end:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _thirty_e_360_days(start: date, end: date) -> int:
    """Compute numerator day count under 30E/360 (Eurobond Basis)."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> float:
    """Compute year fraction under ACT/ACT ISDA by splitting across calendar years."""
    total = 0.0
    for yr in range(start.year, end.year + 1):
        seg_start = max(start, date(yr, 1, 1))
        seg_end = min(end, date(yr + 1, 1, 1))
        if seg_end > seg_start:
            basis = 366.0 if calendar.isleap(yr) else 365.0
            total += (seg_end - seg_start).days / basis
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Calculate the year fraction between start (inclusive) and end (exclusive).

    For ACT/ACT ICMA, ref_start, ref_end (the regular notional period dates)
    and coupon frequency must be provided.
    """
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_days(start, end) / 360.0

    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360_days(start, end) / 360.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency or frequency <= 0:
            raise ValueError(
                "ACT/ACT ICMA requires ref_start, ref_end, and a positive frequency."
            )
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("ref_end must be strictly after ref_start for ACT/ACT ICMA.")
        return (end - start).days / (frequency * ref_days)

    raise ValueError(f"Unsupported day-count convention: {convention}")
