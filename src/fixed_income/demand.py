"""Price elasticity of demand estimation via log-log OLS with Student-t CIs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ElasticityReport:
    """Log-log OLS regression output for constant-elasticity demand."""

    n_obs: int
    elasticity: float
    intercept: float
    std_error: float
    ci_low: float
    ci_high: float
    r_squared: float
    is_elastic: bool
    price_cut_raises_revenue: bool


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) on [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_ppf(prob: float, df: int) -> float:
    """Compute inverse CDF (quantile) of Student's t-distribution via bisection."""
    if not (0.0 < prob < 1.0):
        raise ValueError("prob must lie strictly inside (0, 1).")
    if df <= 0:
        raise ValueError("Degrees of freedom df must be positive.")

    if prob == 0.5:
        return 0.0

    sign = 1.0 if prob > 0.5 else -1.0
    target_two_sided = 2.0 * (1.0 - max(prob, 1.0 - prob))

    lo, hi = 0.0, 100.0
    while _regularized_incomplete_beta(0.5 * df, 0.5, df / (df + hi * hi)) > target_two_sided:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        p_tail = _regularized_incomplete_beta(0.5 * df, 0.5, df / (df + mid * mid))
        if p_tail > target_two_sided:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break

    return sign * 0.5 * (lo + hi)


def estimate_demand_elasticity(
    prices: list[float] | np.ndarray,
    quantities: list[float] | np.ndarray,
    confidence_level: float = 0.95,
) -> ElasticityReport:
    """Fit ln(q) = intercept + elasticity * ln(p) via OLS with Student-t CI.

    Demand is classified as statistically elastic only when the entire confidence
    interval lies strictly below -1.0 (upper bound < -1.0).
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)

    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.size != q_arr.size:
        raise ValueError("prices and quantities must be 1D arrays of equal length.")
    n = int(p_arr.size)
    if n < 3:
        raise ValueError("At least 3 observations are required for OLS with t-CI.")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise ValueError("All prices and quantities must be strictly positive.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly inside (0, 1).")

    x = np.log(p_arr)
    y = np.log(q_arr)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-15:
        raise ValueError("Prices show no variation; elasticity is unidentifiable.")

    slope = float(np.dot(dx, dy) / sxx)
    intercept = y_mean - slope * x_mean

    residuals = y - (intercept + slope * x)
    sse = float(np.dot(residuals, residuals))
    sst = float(np.dot(dy, dy))
    r_squared = 1.0 - (sse / sst) if sst > 0.0 else 1.0

    df = n - 2
    s2 = sse / df
    se_slope = math.sqrt(s2 / sxx)

    alpha = 1.0 - confidence_level
    t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
    margin = t_crit * se_slope
    ci_low = slope - margin
    ci_high = slope + margin

    is_elastic = ci_high < -1.0
    return ElasticityReport(
        n_obs=n,
        elasticity=slope,
        intercept=intercept,
        std_error=se_slope,
        ci_low=ci_low,
        ci_high=ci_high,
        r_squared=r_squared,
        is_elastic=is_elastic,
        price_cut_raises_revenue=is_elastic,
    )
