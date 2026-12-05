"""Fixed-income instrument definitions and settlement-date compilation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fixed_income.conventions import (
    BusinessDayRule,
    DayCountConvention,
    HolidayCalendar,
    year_fraction,
)
from fixed_income.schedule import CouponPeriod, Frequency, generate_schedule


@dataclass(frozen=True)
class FixedRateBond:
    """Immutable term-sheet specification for a fixed-rate or zero-coupon bond."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    face_value: float = 100.0
    frequency: int | Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    business_day_rule: BusinessDayRule = BusinessDayRule.FOLLOWING
    end_of_month: bool = True

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise ValueError("bond_id must be non-empty.")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date.")
        if self.face_value <= 0.0:
            raise ValueError("face_value must be positive.")
        if self.coupon_rate < 0.0:
            raise ValueError("coupon_rate cannot be negative.")
        freq_val = int(self.frequency)
        if freq_val not in (0, 1, 2, 4, 12):
            raise ValueError(f"Unsupported coupon frequency: {self.frequency}")
        if freq_val == 0 and self.coupon_rate != 0.0:
            raise ValueError("Zero-coupon bonds (frequency=0) must have coupon_rate=0.")

    def schedule(self, calendar: HolidayCalendar | None = None) -> tuple[CouponPeriod, ...]:
        """Generate the coupon periods for this bond."""
        return generate_schedule(
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            frequency=self.frequency,
            calendar=calendar,
            business_day_rule=self.business_day_rule,
            end_of_month=self.end_of_month,
        )


@dataclass(frozen=True)
class CashFlow:
    """Single future bond cash flow."""

    accrual_date: date
    payment_date: date
    amount: float
    period_time: float


@dataclass(frozen=True)
class CompiledInstrument:
    """Settlement-specific compiled representation ready for pricing and risk."""

    bond: FixedRateBond
    settlement_date: date
    compounding_frequency: int
    accrued_interest: float
    cash_flows: tuple[CashFlow, ...]
    period_times: tuple[float, ...]
    amounts: tuple[float, ...]
    payment_dates: tuple[date, ...]


def _period_year_fraction(
    start: date,
    end: date,
    day_count: DayCountConvention,
    period: CouponPeriod,
    freq: int,
) -> float:
    return year_fraction(
        start,
        end,
        day_count,
        ref_start=period.ref_start,
        ref_end=period.ref_end,
        frequency=freq,
    )


def compile_instrument(
    bond: FixedRateBond,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> CompiledInstrument:
    """Compile a bond at settlement_date into accrued interest and discounted flows."""
    if settlement_date < bond.issue_date:
        raise ValueError(
            f"settlement_date {settlement_date} precedes issue_date {bond.issue_date}."
        )
    if settlement_date >= bond.maturity_date:
        raise ValueError(
            f"settlement_date {settlement_date} must be strictly before maturity_date {bond.maturity_date}."
        )

    periods = bond.schedule(calendar)
    freq = int(bond.frequency)

    if freq == 0:
        # Zero-coupon bond uses semi-annual bond-equivalent compounding by street convention.
        comp_freq = 2
        if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
            yf = (bond.maturity_date - settlement_date).days / 365.0
        else:
            yf = year_fraction(settlement_date, bond.maturity_date, bond.day_count)
        t_periods = yf * comp_freq
        pay_dt = periods[-1].payment_date
        cf = CashFlow(
            accrual_date=bond.maturity_date,
            payment_date=pay_dt,
            amount=bond.face_value,
            period_time=t_periods,
        )
        return CompiledInstrument(
            bond=bond,
            settlement_date=settlement_date,
            compounding_frequency=comp_freq,
            accrued_interest=0.0,
            cash_flows=(cf,),
            period_times=(t_periods,),
            amounts=(bond.face_value,),
            payment_dates=(pay_dt,),
        )

    active_idx = None
    for idx, p in enumerate(periods):
        if p.accrual_start <= settlement_date < p.accrual_end:
            active_idx = idx
            break

    if active_idx is None:
        raise RuntimeError("Failed to locate active coupon period for settlement_date.")

    active = periods[active_idx]
    accrued_yf = _period_year_fraction(
        active.accrual_start, settlement_date, bond.day_count, active, freq
    )
    accrued = bond.face_value * bond.coupon_rate * accrued_yf

    rem_yf = _period_year_fraction(
        settlement_date, active.accrual_end, bond.day_count, active, freq
    )
    notional_yf = _period_year_fraction(
        active.ref_start, active.ref_end, bond.day_count, active, freq
    )
    if notional_yf <= 0.0:
        raise ValueError("Notional reference period must have positive year fraction.")

    w = rem_yf / notional_yf
    regular_coupon = bond.face_value * bond.coupon_rate / freq

    flows: list[CashFlow] = []
    for offset, p in enumerate(periods[active_idx:]):
        if p.is_stub:
            stub_yf = _period_year_fraction(
                p.accrual_start, p.accrual_end, bond.day_count, p, freq
            )
            coupon_amt = bond.face_value * bond.coupon_rate * stub_yf
        else:
            coupon_amt = regular_coupon

        principal_amt = bond.face_value if p.accrual_end == bond.maturity_date else 0.0
        total_amt = coupon_amt + principal_amt
        t_per = w + offset
        flows.append(
            CashFlow(
                accrual_date=p.accrual_end,
                payment_date=p.payment_date,
                amount=total_amt,
                period_time=t_per,
            )
        )

    return CompiledInstrument(
        bond=bond,
        settlement_date=settlement_date,
        compounding_frequency=freq,
        accrued_interest=accrued,
        cash_flows=tuple(flows),
        period_times=tuple(cf.period_time for cf in flows),
        amounts=tuple(cf.amount for cf in flows),
        payment_dates=tuple(cf.payment_date for cf in flows),
    )
