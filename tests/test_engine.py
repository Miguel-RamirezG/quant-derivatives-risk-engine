"""Smoke tests de arquitectura/importación y pruebas de integración cruzada."""

from __future__ import annotations

import numpy as np
import pytest

import quant_engine
from quant_engine import (
    Greeks,
    MarketParams,
    MonteCarloResult,
    OptionSpec,
    RiskSummary,
    black_scholes_greeks,
    black_scholes_price,
    finite_difference_greeks,
    price_european_mc,
)

PENDING_IMPL = pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Pendiente de implementación matemática por el autor.",
    strict=True,
)


def test_package_imports_and_public_api() -> None:
    """Verifica que el paquete editable se importa correctamente y expone su API pública."""
    assert quant_engine.__version__ == "0.1.0"
    for symbol in quant_engine.__all__:
        assert hasattr(quant_engine, symbol), f"Falta símbolo público en quant_engine: {symbol}"


def test_data_contracts_immutability() -> None:
    """Comprueba la instanciación e inmutabilidad de los dataclasses de contrato."""
    market = MarketParams(spot=100.0, rate=0.05, volatility=0.20)
    spec = OptionSpec(strike=100.0, maturity=1.0, option_type="call")
    mc_res = MonteCarloResult(price=10.45, std_error=0.02, conf_interval=(10.41, 10.49), n_paths=10_000)
    greeks = Greeks(delta=0.63, gamma=0.018, vega=37.5, theta=-6.4, rho=53.2)
    risk = RiskSummary(confidence_level=0.95, var=0.03, cvar=0.04, mean_loss=0.0, std_loss=0.02)

    assert market.spot == 100.0
    assert spec.option_type == "call"
    assert mc_res.n_paths == 10_000
    assert greeks.gamma > 0.0
    assert risk.cvar >= risk.var


@PENDING_IMPL
def test_integration_mc_converges_to_black_scholes(
    standard_market: MarketParams,
    atm_call_spec: OptionSpec,
) -> None:
    """El precio Monte Carlo europeo debe caer dentro de 3 errores estándar del valor Black-Scholes."""
    bs_price = black_scholes_price(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type=atm_call_spec.option_type,
        dividend_yield=standard_market.dividend_yield,
    )
    mc_res = price_european_mc(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type=atm_call_spec.option_type,
        dividend_yield=standard_market.dividend_yield,
        n_paths=100_000,
        antithetic=True,
        seed=42,
    )
    assert abs(mc_res.price - bs_price) <= 3.0 * mc_res.std_error


@PENDING_IMPL
def test_integration_finite_diff_greeks_match_analytical(
    standard_market: MarketParams,
    atm_call_spec: OptionSpec,
) -> None:
    """Las Griegas por diferencias finitas aplicadas a Black-Scholes deben coincidir con las analíticas."""
    analytical = black_scholes_greeks(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type=atm_call_spec.option_type,
    )
    numerical = finite_difference_greeks(
        pricer=black_scholes_price,
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type=atm_call_spec.option_type,
    )
    assert np.isclose(numerical.delta, analytical.delta, rtol=1e-4, atol=1e-5)
    assert np.isclose(numerical.gamma, analytical.gamma, rtol=1e-3, atol=1e-5)
    assert np.isclose(numerical.vega, analytical.vega, rtol=1e-4, atol=1e-4)
    assert np.isclose(numerical.theta, analytical.theta, rtol=1e-3, atol=1e-3)
    assert np.isclose(numerical.rho, analytical.rho, rtol=1e-4, atol=1e-4)
