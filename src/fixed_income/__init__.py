"""Fixed-income deterministic bond pricing and analytics package."""

from fixed_income.analytics import (
    RiskMetrics,
    clean_price,
    compute_risk_metrics,
    convexity,
    dirty_price,
    dv01,
    macaulay_duration,
    modified_duration,
    yield_to_maturity,
)
from fixed_income.conventions import (
    BusinessDayRule,
    DayCountConvention,
    HolidayCalendar,
    adjust_business_day,
    year_fraction,
)
from fixed_income.curves import DiscountCurve, price_from_discount_curve, solve_z_spread
from fixed_income.demand import ElasticityReport, estimate_demand_elasticity
from fixed_income.instruments import CompiledInstrument, FixedRateBond, compile_instrument
from fixed_income.portfolio import PortfolioBatchResult, VectorizedPortfolio
from fixed_income.schedule import CouponPeriod, Frequency, generate_schedule

__all__ = [
    "BusinessDayRule",
    "CompiledInstrument",
    "CouponPeriod",
    "DayCountConvention",
    "DiscountCurve",
    "ElasticityReport",
    "FixedRateBond",
    "Frequency",
    "HolidayCalendar",
    "PortfolioBatchResult",
    "RiskMetrics",
    "VectorizedPortfolio",
    "adjust_business_day",
    "clean_price",
    "compile_instrument",
    "compute_risk_metrics",
    "convexity",
    "dirty_price",
    "dv01",
    "estimate_demand_elasticity",
    "generate_schedule",
    "macaulay_duration",
    "modified_duration",
    "price_from_discount_curve",
    "solve_z_spread",
    "year_fraction",
    "yield_to_maturity",
]
