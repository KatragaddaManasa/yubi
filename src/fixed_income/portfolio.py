"""Vectorized CSR portfolio pricing, risk, and implied-yield engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from fixed_income.analytics import MAX_YIELD_SEARCH, MIN_YIELD_BOUND
from fixed_income.instruments import CompiledInstrument


@dataclass(frozen=True)
class PortfolioBatchResult:
    """Vectorized valuation and sensitivity arrays for a bond portfolio."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


class VectorizedPortfolio:
    """Flat CSR-style NumPy container for deterministic batch bond repricing."""

    def __init__(self, instruments: Sequence[CompiledInstrument]) -> None:
        self.n_bonds = len(instruments)
        self.bond_ids = tuple(inst.bond.bond_id for inst in instruments)

        if self.n_bonds == 0:
            self.freqs = np.empty(0, dtype=np.float64)
            self.accrued = np.empty(0, dtype=np.float64)
            self.coupons = np.empty(0, dtype=np.float64)
            self.offsets = np.empty(0, dtype=np.int64)
            self.cf_bond_idx = np.empty(0, dtype=np.int64)
            self.cf_amounts = np.empty(0, dtype=np.float64)
            self.cf_times = np.empty(0, dtype=np.float64)
            return

        freqs = np.empty(self.n_bonds, dtype=np.float64)
        accrued = np.empty(self.n_bonds, dtype=np.float64)
        coupons = np.empty(self.n_bonds, dtype=np.float64)
        offsets = np.empty(self.n_bonds, dtype=np.int64)

        total_flows = sum(len(inst.amounts) for inst in instruments)
        cf_bond_idx = np.empty(total_flows, dtype=np.int64)
        cf_amounts = np.empty(total_flows, dtype=np.float64)
        cf_times = np.empty(total_flows, dtype=np.float64)

        cursor = 0
        for i, inst in enumerate(instruments):
            k = len(inst.amounts)
            if k == 0:
                raise ValueError(f"Instrument {inst.bond.bond_id} has zero future cash flows.")
            freqs[i] = float(inst.compounding_frequency)
            accrued[i] = inst.accrued_interest
            coupons[i] = inst.bond.coupon_rate
            offsets[i] = cursor

            end = cursor + k
            cf_bond_idx[cursor:end] = i
            cf_amounts[cursor:end] = inst.amounts
            cf_times[cursor:end] = inst.period_times
            cursor = end

        self.freqs = freqs
        self.accrued = accrued
        self.coupons = coupons
        self.offsets = offsets
        self.cf_bond_idx = cf_bond_idx
        self.cf_amounts = cf_amounts
        self.cf_times = cf_times

    @classmethod
    def from_compiled(cls, instruments: Sequence[CompiledInstrument]) -> VectorizedPortfolio:
        """Construct a VectorizedPortfolio from compiled instruments."""
        return cls(instruments)

    def _validate_yields(self, yields: np.ndarray) -> np.ndarray:
        y = np.asarray(yields, dtype=np.float64)
        if y.shape != (self.n_bonds,):
            raise ValueError(f"Expected yields shape ({self.n_bonds},), got {y.shape}.")
        if self.n_bonds == 0:
            return y
        if not np.all(np.isfinite(y)):
            raise ValueError("All yields must be finite.")
        if np.any(y < MIN_YIELD_BOUND) or np.any(1.0 + y / self.freqs <= 0.0):
            raise ValueError(f"Yields must satisfy y >= {MIN_YIELD_BOUND:.2f} and 1 + y/f > 0.")
        return y

    def _eval_batch(
        self, yields: np.ndarray, *, with_second_order: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        y = self._validate_yields(yields)
        if self.n_bonds == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty if with_second_order else None, empty

        bases = 1.0 + y / self.freqs
        cf_bases = bases[self.cf_bond_idx]
        pvs = self.cf_amounts * np.power(cf_bases, -self.cf_times)
        t_pvs = self.cf_times * pvs

        dirty = np.add.reduceat(pvs, self.offsets)
        t_pv_sum = np.add.reduceat(t_pvs, self.offsets)

        inv_fb = 1.0 / (self.freqs * bases)
        dp_dy = -t_pv_sum * inv_fb
        weighted_years = t_pv_sum / self.freqs

        d2p_dy2 = None
        if with_second_order:
            t_tp1_pvs = t_pvs * (self.cf_times + 1.0)
            t_tp1_sum = np.add.reduceat(t_tp1_pvs, self.offsets)
            d2p_dy2 = t_tp1_sum * (inv_fb * inv_fb)

        return dirty, dp_dy, d2p_dy2, weighted_years

    def dirty_prices(self, yields: np.ndarray) -> np.ndarray:
        """Compute vectorized dirty prices for all bonds in the portfolio."""
        y = self._validate_yields(yields)
        if self.n_bonds == 0:
            return np.empty(0, dtype=np.float64)
        bases = 1.0 + y / self.freqs
        pvs = self.cf_amounts * np.power(bases[self.cf_bond_idx], -self.cf_times)
        return np.add.reduceat(pvs, self.offsets)

    def clean_prices(self, yields: np.ndarray) -> np.ndarray:
        """Compute vectorized clean prices for all bonds in the portfolio."""
        return self.dirty_prices(yields) - self.accrued

    def modified_durations(self, yields: np.ndarray) -> np.ndarray:
        """Compute vectorized modified durations in years."""
        dirty, dp_dy, _, _ = self._eval_batch(yields, with_second_order=False)
        return -dp_dy / dirty

    def price_and_risk(self, yields: np.ndarray) -> PortfolioBatchResult:
        """Compute dirty/clean prices, durations, convexity, and DV01 in one pass."""
        dirty, dp_dy, d2p_dy2, weighted_years = self._eval_batch(
            yields, with_second_order=True
        )
        assert d2p_dy2 is not None
        return PortfolioBatchResult(
            dirty_prices=dirty,
            clean_prices=dirty - self.accrued,
            macaulay_durations=weighted_years / dirty,
            modified_durations=-dp_dy / dirty,
            convexities=d2p_dy2 / dirty,
            dv01s=-dp_dy * 1e-4,
        )

    def implied_yields(
        self,
        prices: np.ndarray,
        *,
        is_clean: bool = True,
        tol: float = 1e-12,
        max_iter: int = 80,
    ) -> np.ndarray:
        """Solve vectorized YTM for every bond using safeguarded Newton-bisection."""
        p_arr = np.asarray(prices, dtype=np.float64)
        if p_arr.shape != (self.n_bonds,):
            raise ValueError(f"Expected prices shape ({self.n_bonds},), got {p_arr.shape}.")
        if self.n_bonds == 0:
            return np.empty(0, dtype=np.float64)

        target_dirty = p_arr + self.accrued if is_clean else p_arr
        if np.any(target_dirty <= 0.0) or not np.all(np.isfinite(target_dirty)):
            raise ValueError("All target dirty prices must be finite and strictly positive.")

        lo = np.maximum(MIN_YIELD_BOUND, -self.freqs + 1e-9)
        p_lo = self.dirty_prices(lo)
        if np.any(target_dirty > p_lo):
            bad_idx = int(np.argmax(target_dirty > p_lo))
            raise ValueError(
                f"Target price for bond index {bad_idx} ({self.bond_ids[bad_idx]}) "
                f"exceeds maximum price at yield floor."
            )

        hi = np.maximum(self.coupons, 0.05)
        while True:
            p_hi = self.dirty_prices(hi)
            need_wider = p_hi > target_dirty
            if not np.any(need_wider):
                break
            hi = np.where(need_wider, hi * 2.0, hi)
            if np.any(hi > MAX_YIELD_SEARCH):
                raise ValueError("Target price too low to bracket within maximum yield bound.")

        y = np.clip(self.coupons.copy(), lo + 1e-6, hi - 1e-6)
        for _ in range(max_iter):
            p_val, dp_dy, _, _ = self._eval_batch(y, with_second_order=False)
            diff = p_val - target_dirty
            converged = (np.abs(diff) <= tol) | ((hi - lo) <= tol * np.maximum(1.0, np.abs(y)))
            if np.all(converged):
                break

            lo = np.where((~converged) & (diff > 0.0), y, lo)
            hi = np.where((~converged) & (diff <= 0.0), y, hi)

            with np.errstate(divide="ignore", invalid="ignore"):
                newton_y = y - diff / dp_dy

            use_newton = (
                (~converged)
                & (dp_dy < 0.0)
                & np.isfinite(newton_y)
                & (newton_y > lo)
                & (newton_y < hi)
            )
            midpoint = 0.5 * (lo + hi)
            y = np.where(converged, y, np.where(use_newton, newton_y, midpoint))

        return y
