r"""Demostración end-to-end de los cuatro bloques de ``quant_engine``.

Ejecutar una vez implementados los módulos en ``src/quant_engine/``:
    .\.venv\Scripts\python.exe examples\run_full_demo.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_engine import (
    black_scholes_greeks,
    black_scholes_price,
    composite_trapezoid,
    finite_difference_greeks,
    gauss_legendre,
    portfolio_pnl_from_paths,
    price_asian_mc,
    price_european_mc,
    simulate_correlated_gbm_paths,
    summarize_risk,
)


def main() -> None:
    """Orquesta la demo de integración, pricing, simulación Cholesky y VaR/CVaR."""
    print("=== quant-derivatives-risk-engine :: Demo End-to-End ===")

    try:
        # 1. Integración numérica
        trap = composite_trapezoid(np.sin, 0.0, float(np.pi), n=1000)
        gl = gauss_legendre(np.sin, 0.0, float(np.pi), n=16)
        print(f"[1] Integración sin(x) en [0, pi] -> Trapecio: {trap:.6f} | Gauss-Legendre: {gl:.12f}")

        # 2. Pricing de derivados (Europea BS vs MC y Asiática MC)
        bs_call = black_scholes_price(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20)
        mc_call = price_european_mc(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20, seed=42)
        asian_call = price_asian_mc(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20, seed=42)
        print(f"[2] Call ATM -> BS: {bs_call:.4f} | MC: {mc_call.price:.4f} ± {mc_call.std_error:.4f} | Asiática: {asian_call.price:.4f}")

        # 3. Simulación multi-activo correlacionada (Cholesky)
        corr = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]], dtype=np.float64)
        paths = simulate_correlated_gbm_paths(
            spots=np.array([100.0, 50.0, 200.0]),
            rates=0.05,
            volatilities=np.array([0.20, 0.30, 0.25]),
            corr_matrix=corr,
            maturity=1.0,
            n_steps=252,
            n_paths=10_000,
            seed=42,
        )

        # 4. Riesgo de cartera (VaR / CVaR) y Griegas (Analíticas vs Diferencias Finitas)
        pnl = portfolio_pnl_from_paths(paths, weights=np.array([0.4, 0.3, 0.3]), initial_value=1_000_000.0)
        risk_99 = summarize_risk(pnl, confidence_level=0.99)
        g_bs = black_scholes_greeks(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.20)
        g_fd = finite_difference_greeks(
            pricer=black_scholes_price,
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            volatility=0.20,
        )

        summary_df = pd.DataFrame(
            {
                "Analítica": [g_bs.delta, g_bs.gamma, g_bs.vega, g_bs.theta, g_bs.rho],
                "Dif. Finitas": [g_fd.delta, g_fd.gamma, g_fd.vega, g_fd.theta, g_fd.rho],
            },
            index=["Delta", "Gamma", "Vega", "Theta", "Rho"],
        )
        print(f"[4] VaR 99%: {risk_99.var:,.2f} | CVaR 99%: {risk_99.cvar:,.2f}")
        print(summary_df)
    except NotImplementedError as exc:
        print(f"Demo en pausa (módulo pendiente de implementación): {exc}")


if __name__ == "__main__":
    main()
