"""Tests unitarios e invariantes de riesgo para ``quant_engine.risk_metrics``."""

from __future__ import annotations

import numpy as np
import pytest

from quant_engine.risk_metrics import (
    historical_cvar,
    historical_var,
    portfolio_pnl_from_paths,
    summarize_risk,
)

PENDING_IMPL = pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Pendiente de implementación matemática por el autor.",
    strict=True,
)


@PENDING_IMPL
def test_cvar_dominates_var_positive_loss_convention() -> None:
    """Invariante de coherencia en colas: CVaR_alpha >= VaR_alpha > 0 bajo pérdida positiva."""
    rng = np.random.default_rng(42)
    pnl = rng.normal(loc=0.0, scale=10.0, size=20_000)

    for alpha in (0.95, 0.99):
        var = historical_var(pnl, confidence_level=alpha)
        cvar = historical_cvar(pnl, confidence_level=alpha)
        assert var > 0.0
        assert cvar >= var


@PENDING_IMPL
def test_var_monotonicity_in_confidence_level() -> None:
    """Monotonicidad: VaR_99 >= VaR_95 y CVaR_99 >= CVaR_95."""
    rng = np.random.default_rng(123)
    pnl = rng.standard_t(df=4, size=10_000)

    r95 = summarize_risk(pnl, confidence_level=0.95)
    r99 = summarize_risk(pnl, confidence_level=0.99)
    assert r99.var >= r95.var
    assert r99.cvar >= r95.cvar


@PENDING_IMPL
def test_portfolio_pnl_from_paths_shape_and_value() -> None:
    """Comprueba la agregación lineal de retornos terminales ponderados por pesos de cartera."""
    # 2 escenarios, 2 pasos (t=0, t=1), 2 activos
    paths = np.array(
        [
            [[100.0, 200.0], [110.0, 180.0]],  # Retornos: +10%, -10%
            [[100.0, 200.0], [120.0, 220.0]],  # Retornos: +20%, +10%
        ],
        dtype=np.float64,
    )
    weights = np.array([0.5, 0.5], dtype=np.float64)
    pnl = portfolio_pnl_from_paths(paths, weights=weights, initial_value=1_000.0)
    assert np.allclose(pnl, np.array([0.0, 150.0]), atol=1e-12)
