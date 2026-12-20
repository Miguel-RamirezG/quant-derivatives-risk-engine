"""Tests unitarios e invariantes numéricos para ``quant_engine.quadrature``."""

from __future__ import annotations

import numpy as np
import pytest

from quant_engine.quadrature import composite_trapezoid, gauss_legendre

PENDING_IMPL = pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Pendiente de implementación matemática por el autor.",
    strict=True,
)


def test_composite_trapezoid_validates_inputs() -> None:
    """Validación de dominio ya implementada en ``composite_trapezoid``."""
    with pytest.raises(ValueError):
        composite_trapezoid(lambda x: x, a=0.0, b=1.0, n=0)
    with pytest.raises(ValueError):
        composite_trapezoid(lambda x: x, a=2.0, b=1.0, n=10)


@PENDING_IMPL
def test_composite_trapezoid_sin_integral() -> None:
    """Integral de sin(x) en [0, pi] debe aproximar 2.0 con error O(dx^2)."""
    approx = composite_trapezoid(np.sin, a=0.0, b=float(np.pi), n=2000)
    assert np.isclose(approx, 2.0, atol=1e-5)


@PENDING_IMPL
def test_gauss_legendre_exact_for_polynomials() -> None:
    """Gauss-Legendre con n=4 debe integrar exactamente polinomios de grado <= 7."""
    # Integral de x^7 + 3x^4 - 2x + 1 en [-1, 2]
    poly = lambda x: x**7 + 3.0 * x**4 - 2.0 * x + 1.0
    exact = (2.0**8 - (-1.0) ** 8) / 8.0 + 3.0 * (2.0**5 - (-1.0) ** 5) / 5.0 - (2.0**2 - (-1.0) ** 2) + 3.0
    approx = gauss_legendre(poly, a=-1.0, b=2.0, n=4)
    assert np.isclose(approx, exact, atol=1e-12)


@PENDING_IMPL
def test_gauss_legendre_validates_inputs() -> None:
    """Gauss-Legendre debe lanzar ValueError si n < 1 o b <= a."""
    with pytest.raises(ValueError):
        gauss_legendre(np.exp, a=0.0, b=1.0, n=0)
    with pytest.raises(ValueError):
        gauss_legendre(np.exp, a=1.0, b=1.0, n=8)
