"""CLI entry point for valuation, curve analytics, demand fit, and batch benchmarking."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from fixed_income.analytics import compute_risk_metrics, yield_to_maturity
from fixed_income.conventions import BusinessDayRule, DayCountConvention, HolidayCalendar
from fixed_income.curves import DiscountCurve, price_from_discount_curve, solve_z_spread
from fixed_income.demand import estimate_demand_elasticity
from fixed_income.instruments import CompiledInstrument, FixedRateBond, compile_instrument
from fixed_income.portfolio import VectorizedPortfolio


def _generate_synthetic_portfolio(
    n_bonds: int, seed: int = 42
) -> tuple[list[CompiledInstrument], np.ndarray]:
    rng = np.random.default_rng(seed)
    base_settle = date(2026, 6, 15)
    cal = HolidayCalendar()
    conventions = (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    )
    freqs = (1, 2, 4)

    compiled: list[CompiledInstrument] = []
    yields = np.empty(n_bonds, dtype=np.float64)

    for i in range(n_bonds):
        issue = date(2020 + int(rng.integers(0, 6)), int(rng.integers(1, 13)), int(rng.integers(1, 28)))
        mat_years = int(rng.integers(2, 26))
        maturity = date(base_settle.year + mat_years, issue.month, min(issue.day, 28))
        if maturity <= base_settle + timedelta(days=30):
            maturity = base_settle + timedelta(days=365 * 3)

        coupon = round(float(rng.uniform(0.02, 0.085)), 4)
        freq = freqs[int(rng.integers(0, len(freqs)))]
        dc = conventions[int(rng.integers(0, len(conventions)))]

        bond = FixedRateBond(
            bond_id=f"SYN-{i:06d}",
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            face_value=100.0,
            frequency=freq,
            day_count=dc,
            business_day_rule=BusinessDayRule.MODIFIED_FOLLOWING,
        )
        compiled.append(compile_instrument(bond, base_settle, cal))
        yields[i] = float(rng.uniform(0.025, 0.08))

    return compiled, yields


def run_benchmark(n_bonds: int = 20_000, n_ticks: int = 25, seed: int = 42) -> dict[str, Any]:
    """Run reproducible vectorized batch repricing and implied-yield benchmarks."""
    t_compile_0 = time.perf_counter()
    compiled, base_yields = _generate_synthetic_portfolio(n_bonds=n_bonds, seed=seed)
    t_compile_1 = time.perf_counter()

    portfolio = VectorizedPortfolio.from_compiled(compiled)
    t_pack_1 = time.perf_counter()

    rng = np.random.default_rng(seed + 1)
    reprice_ms: list[float] = []
    for _ in range(n_ticks):
        tick_yields = base_yields + rng.normal(0.0, 0.0005, size=n_bonds)
        t0 = time.perf_counter()
        _ = portfolio.dirty_prices(tick_yields)
        t1 = time.perf_counter()
        reprice_ms.append((t1 - t0) * 1000.0)

    target_clean = portfolio.clean_prices(base_yields)
    t_ytm_0 = time.perf_counter()
    solved_yields = portfolio.implied_yields(target_clean, is_clean=True)
    t_ytm_1 = time.perf_counter()
    max_ytm_err = float(np.max(np.abs(solved_yields - base_yields)))

    reprice_arr = np.asarray(reprice_ms, dtype=np.float64)
    p50_ms = float(np.percentile(reprice_arr, 50))
    p95_ms = float(np.percentile(reprice_arr, 95))
    throughput = n_bonds / (p50_ms / 1000.0) if p50_ms > 0 else 0.0

    return {
        "n_bonds": n_bonds,
        "total_cash_flows": int(portfolio.cf_amounts.size),
        "n_ticks": n_ticks,
        "compile_seconds": round(t_compile_1 - t_compile_0, 4),
        "pack_seconds": round(t_pack_1 - t_compile_1, 4),
        "reprice_p50_ms": round(p50_ms, 3),
        "reprice_p95_ms": round(p95_ms, 3),
        "throughput_bonds_per_sec": round(throughput, 1),
        "implied_yield_solve_seconds": round(t_ytm_1 - t_ytm_0, 4),
        "max_yield_roundtrip_error": max_ytm_err,
    }


def run_pipeline(input_path: Path, output_dir: Path, bench_n: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute end-to-end sample valuation, curve/z-spread, elasticity, and benchmark."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    settle = date.fromisoformat(payload["settlement_date"])
    holidays = [date.fromisoformat(d) for d in payload.get("holidays", [])]
    cal = HolidayCalendar.from_dates(holidays)

    curve = DiscountCurve.from_zero_rates(
        reference_date=settle,
        points=[(float(t), float(r)) for t, r in payload["zero_curve"]],
    )

    compiled_list: list[CompiledInstrument] = []
    market_clean_prices: list[float] = []

    for item in payload["bonds"]:
        bond = FixedRateBond(
            bond_id=item["bond_id"],
            issue_date=date.fromisoformat(item["issue_date"]),
            maturity_date=date.fromisoformat(item["maturity_date"]),
            coupon_rate=float(item["coupon_rate"]),
            face_value=float(item.get("face_value", 100.0)),
            frequency=int(item["frequency"]),
            day_count=DayCountConvention(item["day_count"]),
            business_day_rule=BusinessDayRule(item["business_day_rule"]),
            end_of_month=bool(item.get("end_of_month", True)),
        )
        compiled_list.append(compile_instrument(bond, settle, cal))
        market_clean_prices.append(float(item["market_clean_price"]))

    bond_reports: list[dict[str, Any]] = []
    scalar_yields: list[float] = []

    for inst, mkt_clean in zip(compiled_list, market_clean_prices):
        ytm = yield_to_maturity(inst, mkt_clean, is_clean=True)
        metrics = compute_risk_metrics(inst, ytm)
        curve_dirty = price_from_discount_curve(inst, curve, z_spread=0.0)
        z_sprd = solve_z_spread(inst, curve, mkt_clean, is_clean=True)

        scalar_yields.append(ytm)
        bond_reports.append(
            {
                "bond_id": inst.bond.bond_id,
                "ytm_pct": round(metrics.ytm * 100.0, 6),
                "clean_price": round(metrics.clean_price, 6),
                "dirty_price": round(metrics.dirty_price, 6),
                "accrued_interest": round(metrics.accrued_interest, 6),
                "macaulay_duration": round(metrics.macaulay_duration, 6),
                "modified_duration": round(metrics.modified_duration, 6),
                "convexity": round(metrics.convexity, 6),
                "dv01": round(metrics.dv01, 6),
                "curve_dirty_price": round(curve_dirty, 6),
                "z_spread_bps": round(z_sprd * 10_000.0, 4),
            }
        )

    portfolio = VectorizedPortfolio.from_compiled(compiled_list)
    batch_yields = portfolio.implied_yields(np.asarray(market_clean_prices), is_clean=True)
    batch_res = portfolio.price_and_risk(batch_yields)
    max_batch_diff = float(np.max(np.abs(batch_yields - np.asarray(scalar_yields))))

    rfq = payload["rfq_demand"]
    elasticity = estimate_demand_elasticity(rfq["prices"], rfq["quantities"])

    valuation_core = {
        "settlement_date": settle.isoformat(),
        "bonds": bond_reports,
        "batch_vs_scalar_max_yield_diff": max_batch_diff,
        "batch_dirty_prices": [round(float(x), 6) for x in batch_res.dirty_prices],
        "demand_elasticity": {
            "n_obs": elasticity.n_obs,
            "elasticity": round(elasticity.elasticity, 6),
            "std_error": round(elasticity.std_error, 6),
            "ci_95": [round(elasticity.ci_low, 6), round(elasticity.ci_high, 6)],
            "r_squared": round(elasticity.r_squared, 6),
            "is_elastic": elasticity.is_elastic,
            "price_cut_raises_revenue": elasticity.price_cut_raises_revenue,
        },
    }
    canonical_bytes = json.dumps(valuation_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()[:16]
    valuation_report = {**valuation_core, "results_sha256_prefix": digest}

    bench_report = run_benchmark(n_bonds=bench_n)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "valuation_report.json").write_text(
        json.dumps(valuation_report, indent=2), encoding="utf-8"
    )
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(bench_report, indent=2), encoding="utf-8"
    )
    return valuation_report, bench_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed-Income Bond Pricing & Analytics CLI")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/bonds.json"),
        help="Path to sample bonds JSON input.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated JSON reports.",
    )
    parser.add_argument(
        "--bench-n",
        type=int,
        default=int(os.environ.get("BENCH_N", "20000")),
        help="Number of synthetic bonds for batch benchmark.",
    )
    args = parser.parse_args()

    valuation, bench = run_pipeline(args.input, args.output_dir, args.bench_n)

    print(f"Settlement Date: {valuation['settlement_date']} | Hash: {valuation['results_sha256_prefix']}")
    print("-" * 102)
    print(
        f"{'Bond ID':<16} {'YTM (%)':>9} {'Clean':>9} {'Dirty':>9} {'Accrued':>8} "
        f"{'ModDur':>8} {'Convex':>8} {'DV01':>8} {'Z-Sprd(bp)':>11}"
    )
    print("-" * 102)
    for row in valuation["bonds"]:
        print(
            f"{row['bond_id']:<16} "
            f"{row['ytm_pct']:>9.4f} "
            f"{row['clean_price']:>9.4f} "
            f"{row['dirty_price']:>9.4f} "
            f"{row['accrued_interest']:>8.4f} "
            f"{row['modified_duration']:>8.4f} "
            f"{row['convexity']:>8.4f} "
            f"{row['dv01']:>8.5f} "
            f"{row['z_spread_bps']:>11.2f}"
        )
    print("-" * 102)
    el = valuation["demand_elasticity"]
    print(
        f"Demand Elasticity: e={el['elasticity']:.4f} "
        f"(95% CI [{el['ci_95'][0]:.4f}, {el['ci_95'][1]:.4f}], "
        f"elastic={el['is_elastic']}, R2={el['r_squared']:.4f})"
    )
    print(
        f"Batch Benchmark ({bench['n_bonds']} bonds, {bench['total_cash_flows']} flows): "
        f"p50={bench['reprice_p50_ms']:.3f} ms ({bench['throughput_bonds_per_sec']:.0f} bonds/s), "
        f"YTM solve={bench['implied_yield_solve_seconds']:.3f} s"
    )
