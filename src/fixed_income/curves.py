"""Zero-coupon discount curve interpolation, curve pricing, and Z-spread solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from fixed_income.conventions import DayCountConvention, year_fraction
from fixed_income.instruments import CompiledInstrument


@dataclass(frozen=True)
class DiscountCurve:
    """Zero-rate discount curve with log-linear DF interpolation and flat-zero extrapolation."""

    reference_date: date
    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365F

    def __post_init__(self) -> None:
        if not self.tenors or len(self.tenors) != len(self.zero_rates):
            raise ValueError("tenors and zero_rates must be non-empty and equal length.")
        if self.tenors[0] <= 0.0:
            raise ValueError("All curve tenors must be strictly positive.")
        for i in range(1, len(self.tenors)):
            if self.tenors[i] <= self.tenors[i - 1]:
                raise ValueError("Curve tenors must be strictly increasing.")

    @classmethod
    def from_zero_rates(
        cls,
        reference_date: date,
        points: list[tuple[float, float]] | tuple[tuple[float, float], ...],
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
    ) -> DiscountCurve:
        """Build a curve from (tenor_years, continuous_zero_rate) pairs."""
        sorted_pts = sorted(points, key=lambda p: p[0])
        return cls(
            reference_date=reference_date,
            tenors=tuple(float(t) for t, _ in sorted_pts),
            zero_rates=tuple(float(r) for _, r in sorted_pts),
            day_count=day_count,
        )

    def zero_rate(self, t_years: float) -> float:
        """Return continuously compounded zero rate at t_years."""
        if t_years <= 0.0:
            return self.zero_rates[0]
        if t_years <= self.tenors[0]:
            return self.zero_rates[0]
        if t_years >= self.tenors[-1]:
            return self.zero_rates[-1]

        # Locate bracketing interval [t_i, t_{i+1}] and interpolate log(DF) linearly.
        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= t_years <= t1:
                r0, r1 = self.zero_rates[i], self.zero_rates[i + 1]
                neg_ln_df0 = r0 * t0
                neg_ln_df1 = r1 * t1
                w = (t_years - t0) / (t1 - t0)
                neg_ln_df = neg_ln_df0 + w * (neg_ln_df1 - neg_ln_df0)
                return neg_ln_df / t_years

        return self.zero_rates[-1]

    def discount_factor(self, t_years: float, spread: float = 0.0) -> float:
        """Return discount factor exp(-(r(t) + spread) * t) for t >= 0."""
        if t_years <= 0.0:
            return 1.0
        r = self.zero_rate(t_years)
        return math.exp(-(r + spread) * t_years)

    def year_fraction_to(self, target_date: date) -> float:
        """Compute curve time in years from reference_date to target_date."""
        if target_date <= self.reference_date:
            return 0.0
        return year_fraction(self.reference_date, target_date, self.day_count)


def price_from_discount_curve(
    inst: CompiledInstrument,
    curve: DiscountCurve,
    z_spread: float = 0.0,
) -> float:
    """Compute dirty price by discounting each cash flow on the zero curve + z_spread."""
    if curve.reference_date != inst.settlement_date:
        raise ValueError(
            f"Curve reference_date {curve.reference_date} must match "
            f"instrument settlement_date {inst.settlement_date}."
        )
    pv = 0.0
    for amt, pay_dt in zip(inst.amounts, inst.payment_dates):
        t_yr = curve.year_fraction_to(pay_dt)
        pv += amt * curve.discount_factor(t_yr, spread=z_spread)
    return pv


def solve_z_spread(
    inst: CompiledInstrument,
    curve: DiscountCurve,
    market_price: float,
    *,
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> float:
    """Solve for the constant continuous Z-spread (decimal) matching market_price."""
    target_dirty = market_price + inst.accrued_interest if is_clean else market_price
    if target_dirty <= 0.0:
        raise ValueError("Target dirty price must be strictly positive.")

    lo = -0.50
    hi = 0.50

    while price_from_discount_curve(inst, curve, z_spread=lo) < target_dirty:
        lo *= 2.0
        if lo < -5.0:
            raise ValueError("Target price is above maximum attainable Z-spread bound.")

    while price_from_discount_curve(inst, curve, z_spread=hi) > target_dirty:
        hi *= 2.0
        if hi > 10.0:
            raise ValueError("Target price is below minimum attainable Z-spread bound.")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        p_mid = price_from_discount_curve(inst, curve, z_spread=mid)
        if abs(p_mid - target_dirty) <= tol or (hi - lo) <= tol:
            return mid
        if p_mid > target_dirty:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)
