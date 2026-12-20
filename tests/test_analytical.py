"""Tests unitarios e invariantes para ``quant_engine.analytical`` (Black-Scholes-Merton)."""

from __future__ import annotations

import numpy as np
import pytest

from quant_engine.analytical import (
    black_scholes_d1_d2,
    black_scholes_greeks,
    black_scholes_price,
)
from quant_engine.types import MarketParams, OptionSpec

PENDING_IMPL = pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Pendiente de implementación matemática por el autor.",
    strict=True,
)


@PENDING_IMPL
def test_black_scholes_d1_d2_relation(standard_market: MarketParams, atm_call_spec: OptionSpec) -> None:
    """Invariante algebraico: d2 = d1 - sigma * sqrt(T)."""
    d1, d2 = black_scholes_d1_d2(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
    )
    assert np.isclose(d1 - d2, standard_market.volatility * np.sqrt(atm_call_spec.maturity), atol=1e-12)


@PENDING_IMPL
def test_black_scholes_put_call_parity(standard_market: MarketParams, atm_call_spec: OptionSpec) -> None:
    """Paridad Put-Call exacta: C - P = S*exp(-qT) - K*exp(-rT)."""
    q = 0.02
    call_price = black_scholes_price(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="call",
        dividend_yield=q,
    )
    put_price = black_scholes_price(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="put",
        dividend_yield=q,
    )
    rhs = standard_market.spot * np.exp(-q * atm_call_spec.maturity) - atm_call_spec.strike * np.exp(
        -standard_market.rate * atm_call_spec.maturity
    )
    assert np.isclose(call_price - put_price, rhs, atol=1e-12)


@PENDING_IMPL
def test_black_scholes_greeks_invariants(standard_market: MarketParams, atm_call_spec: OptionSpec) -> None:
    """Invariantes de Griegas: Delta_call - Delta_put = exp(-qT), Gamma_call == Gamma_put > 0, Vega > 0."""
    call_g = black_scholes_greeks(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="call",
    )
    put_g = black_scholes_greeks(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="put",
    )
    assert np.isclose(call_g.delta - put_g.delta, 1.0, atol=1e-12)
    assert np.isclose(call_g.gamma, put_g.gamma, atol=1e-12)
    assert call_g.gamma > 0.0
    assert call_g.vega > 0.0
    assert np.isclose(call_g.vega, put_g.vega, atol=1e-12)
