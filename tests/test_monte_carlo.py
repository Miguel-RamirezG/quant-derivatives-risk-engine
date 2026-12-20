"""Tests unitarios e invariantes estocásticos para ``quant_engine.monte_carlo``."""

from __future__ import annotations

import numpy as np
import pytest

from quant_engine.monte_carlo import (
    cholesky_factor,
    price_asian_mc,
    price_european_mc,
    simulate_correlated_gbm_paths,
    simulate_gbm_paths,
)
from quant_engine.types import MarketParams, OptionSpec

PENDING_IMPL = pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Pendiente de implementación matemática por el autor.",
    strict=True,
)


@PENDING_IMPL
def test_cholesky_factor_reconstruction(corr_matrix_3x3: np.ndarray) -> None:
    """Invariante matricial: L triangular inferior y L @ L.T == corr_matrix."""
    lower = cholesky_factor(corr_matrix_3x3)
    assert lower.shape == corr_matrix_3x3.shape
    assert np.allclose(np.triu(lower, k=1), 0.0, atol=1e-12)
    assert np.allclose(lower @ lower.T, corr_matrix_3x3, atol=1e-12)


@PENDING_IMPL
def test_cholesky_rejects_non_psd_matrix() -> None:
    """Debe rechazar matrices que no son definidas positivas."""
    invalid_corr = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        cholesky_factor(invalid_corr)


@PENDING_IMPL
def test_simulate_gbm_paths_shape_and_seed_reproducibility(standard_market: MarketParams) -> None:
    """Misma semilla debe producir trayectorias bit a bit idénticas con forma (N, M+1)."""
    p1 = simulate_gbm_paths(
        spot=standard_market.spot,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        maturity=1.0,
        n_steps=50,
        n_paths=1000,
        seed=123,
    )
    p2 = simulate_gbm_paths(
        spot=standard_market.spot,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        maturity=1.0,
        n_steps=50,
        n_paths=1000,
        seed=123,
    )
    assert p1.shape == (1000, 51)
    assert np.allclose(p1[:, 0], standard_market.spot)
    assert np.array_equal(p1, p2)


@PENDING_IMPL
def test_correlated_gbm_empirical_correlation(corr_matrix_3x3: np.ndarray) -> None:
    """La correlación empírica de log-retornos simulados debe converger a la matriz objetivo."""
    spots = np.array([100.0, 50.0, 200.0], dtype=np.float64)
    vols = np.array([0.20, 0.30, 0.25], dtype=np.float64)
    paths = simulate_correlated_gbm_paths(
        spots=spots,
        rates=0.05,
        volatilities=vols,
        corr_matrix=corr_matrix_3x3,
        maturity=1.0,
        n_steps=1,
        n_paths=50_000,
        seed=7,
    )
    assert paths.shape == (50_000, 2, 3)
    log_returns = np.log(paths[:, 1, :] / paths[:, 0, :])
    empirical_corr = np.corrcoef(log_returns, rowvar=False)
    assert np.allclose(empirical_corr, corr_matrix_3x3, atol=0.02)


@PENDING_IMPL
def test_asian_call_cheaper_than_european_call(
    standard_market: MarketParams,
    atm_call_spec: OptionSpec,
) -> None:
    """Una call Asiática ATM (menor volatilidad efectiva del promedio) debe costar menos que una Europea."""
    euro = price_european_mc(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="call",
        n_paths=40_000,
        seed=99,
    )
    asian = price_asian_mc(
        spot=standard_market.spot,
        strike=atm_call_spec.strike,
        maturity=atm_call_spec.maturity,
        rate=standard_market.rate,
        volatility=standard_market.volatility,
        option_type="call",
        average_type="arithmetic",
        n_steps=126,
        n_paths=40_000,
        seed=99,
    )
    assert asian.price < euro.price
