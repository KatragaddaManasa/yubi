"""Scalar bond pricing, safeguarded YTM root-finding, and risk sensitivities."""

from __future__ import annotations

import math
from dataclasses import dataclass

from fixed_income.instruments import CompiledInstrument

MIN_YIELD_BOUND = -0.50
MAX_YIELD_SEARCH = 20.0


@dataclass(frozen=True)
class RiskMetrics:
    """Complete scalar valuation and interest-rate risk summary."""

    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def _check_yield(ytm: float, freq: int) -> None:
    if not math.isfinite(ytm):
        raise ValueError(f"Yield must be finite, got {ytm}.")
    if ytm < MIN_YIELD_BOUND or 1.0 + ytm / freq <= 0.0:
        raise ValueError(
            f"Yield {ytm:.6f} is below minimum supported domain ({MIN_YIELD_BOUND:.2f})."
        )


def _eval_price_and_derivatives(
    inst: CompiledInstrument, ytm: float
) -> tuple[float, float, float, float]:
    """Evaluate (dirty_price, dP/dy, d2P/dy2, weighted_t_sum_years)."""
    freq = inst.compounding_frequency
    _check_yield(ytm, freq)

    base = 1.0 + ytm / freq
    pv_sum = 0.0
    t_pv_sum = 0.0
    t_tp1_pv_sum = 0.0

    for amt, t_per in zip(inst.amounts, inst.period_times):
        df = math.pow(base, -t_per)
        pv = amt * df
        pv_sum += pv
        t_pv_sum += t_per * pv
        t_tp1_pv_sum += t_per * (t_per + 1.0) * pv

    dp_dy = -t_pv_sum / (freq * base)
    d2p_dy2 = t_tp1_pv_sum / ((freq * base) ** 2)
    weighted_years = t_pv_sum / freq
    return pv_sum, dp_dy, d2p_dy2, weighted_years


def dirty_price(inst: CompiledInstrument, ytm: float) -> float:
    """Compute dirty (full) price from annualized yield to maturity."""
    price, _, _, _ = _eval_price_and_derivatives(inst, ytm)
    return price


def clean_price(inst: CompiledInstrument, ytm: float) -> float:
    """Compute clean (quoted) price from annualized yield to maturity."""
    return dirty_price(inst, ytm) - inst.accrued_interest


def yield_to_maturity(
    inst: CompiledInstrument,
    target_price: float,
    *,
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve for annualized YTM using bracketed safeguarded Newton-Raphson.

    Since dirty price is strictly decreasing and convex on y >= -0.50,
    any attainable target price has a unique root.
    """
    target_dirty = target_price + inst.accrued_interest if is_clean else target_price
    if target_dirty <= 0.0:
        raise ValueError("Target dirty price must be strictly positive.")

    freq = inst.compounding_frequency
    lo = max(MIN_YIELD_BOUND, -freq + 1e-9)
    p_lo = dirty_price(inst, lo)
    if target_dirty > p_lo:
        raise ValueError(
            f"Target dirty price {target_dirty:.6f} exceeds maximum attainable price "
            f"{p_lo:.6f} at yield floor {lo:.2f}."
        )

    hi = max(inst.bond.coupon_rate, 0.05)
    while dirty_price(inst, hi) > target_dirty:
        hi *= 2.0
        if hi > MAX_YIELD_SEARCH:
            raise ValueError(
                f"Target dirty price {target_dirty:.6f} is too low to solve within yield <= {MAX_YIELD_SEARCH}."
            )

    y = max(lo + 1e-6, min(hi - 1e-6, inst.bond.coupon_rate))
    for _ in range(max_iter):
        p_val, dp_dy, _, _ = _eval_price_and_derivatives(inst, y)
        diff = p_val - target_dirty
        if abs(diff) <= tol:
            return y

        if diff > 0.0:
            lo = y
        else:
            hi = y

        newton_ok = dp_dy < 0.0
        if newton_ok:
            candidate = y - diff / dp_dy
            if lo < candidate < hi:
                y = candidate
            else:
                y = 0.5 * (lo + hi)
        else:
            y = 0.5 * (lo + hi)

        if (hi - lo) <= tol * max(1.0, abs(y)):
            return y

    return 0.5 * (lo + hi)


def macaulay_duration(inst: CompiledInstrument, ytm: float) -> float:
    """Compute Macaulay duration in years."""
    p_val, _, _, weighted_years = _eval_price_and_derivatives(inst, ytm)
    return weighted_years / p_val


def modified_duration(inst: CompiledInstrument, ytm: float) -> float:
    """Compute modified duration (-1/P * dP/dy) in years."""
    p_val, dp_dy, _, _ = _eval_price_and_derivatives(inst, ytm)
    return -dp_dy / p_val


def convexity(inst: CompiledInstrument, ytm: float) -> float:
    """Compute bond convexity (1/P * d2P/dy2) in years^2."""
    p_val, _, d2p_dy2, _ = _eval_price_and_derivatives(inst, ytm)
    return d2p_dy2 / p_val


def dv01(inst: CompiledInstrument, ytm: float) -> float:
    """Compute dollar value of 1 basis point (0.0001 yield drop)."""
    _, dp_dy, _, _ = _eval_price_and_derivatives(inst, ytm)
    return -dp_dy * 1e-4


def compute_risk_metrics(inst: CompiledInstrument, ytm: float) -> RiskMetrics:
    """Compute all valuation and sensitivity metrics in a single pass."""
    p_dirty, dp_dy, d2p_dy2, weighted_years = _eval_price_and_derivatives(inst, ytm)
    return RiskMetrics(
        dirty_price=p_dirty,
        clean_price=p_dirty - inst.accrued_interest,
        accrued_interest=inst.accrued_interest,
        ytm=ytm,
        macaulay_duration=weighted_years / p_dirty,
        modified_duration=-dp_dy / p_dirty,
        convexity=d2p_dy2 / p_dirty,
        dv01=-dp_dy * 1e-4,
    )
