"""Fixtures compartidos para la suite de pruebas de ``quant_engine``."""

from __future__ import annotations

import numpy as np
import pytest

from quant_engine.types import MarketParams, OptionSpec


@pytest.fixture(scope="session")
def standard_market() -> MarketParams:
    """Parámetros de mercado estándar ATM sin dividendos."""
    return MarketParams(spot=100.0, rate=0.05, volatility=0.20, dividend_yield=0.0)


@pytest.fixture(scope="session")
def atm_call_spec() -> OptionSpec:
    """Especificación estándar de Call Europea ATM a 1 año."""
    return OptionSpec(strike=100.0, maturity=1.0, option_type="call")


@pytest.fixture(scope="session")
def atm_put_spec() -> OptionSpec:
    """Especificación estándar de Put Europea ATM a 1 año."""
    return OptionSpec(strike=100.0, maturity=1.0, option_type="put")


@pytest.fixture(scope="session")
def corr_matrix_3x3() -> np.ndarray:
    """Matriz de correlación 3x3 simétrica definida positiva de referencia."""
    return np.array(
        [
            [1.0, 0.6, 0.3],
            [0.6, 1.0, 0.5],
            [0.3, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
