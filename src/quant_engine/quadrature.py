"""Cuadraturas numéricas deterministas en intervalos cerrados ``[a, b]``.

Bloque 1 del motor cuantitativo:
    - Regla compuesta del trapecio (:func:`composite_trapezoid`).
    - Cuadratura de Gauss-Legendre (:func:`gauss_legendre`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def composite_trapezoid(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 1000,
) -> float:
    r"""Aproxima la integral definida mediante la regla compuesta del trapecio.

    Fórmula matemática esperada:
    .. math::
        \int_a^b f(x)\,dx \approx \Delta x \left[
            \frac{1}{2} f(x_0) + \sum_{i=1}^{n-1} f(x_i) + \frac{1}{2} f(x_n)
        \right], \qquad \Delta x = \frac{b - a}{n}.

    Parameters
    ----------
    f : Callable[[np.ndarray], np.ndarray]
        Función vectorizada evaluable sobre un array 1D ``np.ndarray`` de ``float64``.
    a : float
        Límite inferior de integración.
    b : float
        Límite superior de integración (debe cumplir ``b > a``).
    n : int, default=1000
        Número de subintervalos uniformes (debe cumplir ``n >= 1``).

    Returns
    -------
    float
        Aproximación escalar de :math:`\int_a^b f(x)\,dx` con orden de error
        :math:`\mathcal{O}(\Delta x^2)` para funciones :math:`C^2([a, b])`.

    Raises
    ------
    ValueError
        Si ``n < 1`` o ``b <= a``.
    """
    # 1. Validar que n >= 1 y b > a (lanzar ValueError si falla)
    if n < 1:
        raise ValueError("El número de subintervalos 'n' debe ser >= 1.")
    if b <= a:
        raise ValueError("El límite superior 'b' debe ser mayor que 'a'.")

    # 2. Calcular dx, crear la malla x y evaluar y = f(x)
    dx = (b - a) / n

    # 3. Devolver el área escalar (float)
    raise NotImplementedError(
        "Pendiente: construir la malla x con dx, evaluar f(x) y calcular el área del trapecio."
    )


def gauss_legendre(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 16,
) -> float:
    r"""Aproxima la integral definida mediante cuadratura de Gauss-Legendre.

    Aplica el cambio de variable afín :math:`[-1, 1] \to [a, b]`:
    .. math::
        x_i = \frac{b - a}{2} t_i + \frac{a + b}{2}, \qquad
        \int_a^b f(x)\,dx \approx \frac{b - a}{2} \sum_{i=1}^{n} w_i f(x_i),

    donde :math:`(t_i, w_i)` son los nodos y pesos de Gauss-Legendre de orden ``n``.
    Esta cuadratura integra exactamente polinomios de grado :math:`\le 2n - 1`.

    Parameters
    ----------
    f : Callable[[np.ndarray], np.ndarray]
        Función vectorizada evaluable sobre un array 1D ``np.ndarray``.
    a : float
        Límite inferior de integración.
    b : float
        Límite superior de integración (debe cumplir ``b > a``).
    n : int, default=16
        Número de nodos de cuadratura (debe cumplir ``n >= 1``).

    Returns
    -------
    float
        Aproximación escalar de :math:`\int_a^b f(x)\,dx`.

    Raises
    ------
    ValueError
        Si ``n < 1`` o ``b <= a``.
    """
    # 1. Validar que n >= 1 y b > a
    # 2. Sacar nodos t y pesos w con np.polynomial.legendre.leggauss(n)
    # 3. Cambiar de variable [-1, 1] -> [a, b] y devolver la suma ponderada
    raise NotImplementedError("Pendiente: implementar cuadratura de Gauss-Legendre.")
