"""Contratos de datos tipados para ``quant_engine``.

Define alias de tipos NumPy y estructuras inmutables (``dataclass``) que fijan
las convenciones de unidades, signos y resultados entre los distintos módulos
del motor cuantitativo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

OptionType = Literal["call", "put"]
AverageType = Literal["arithmetic", "geometric"]

Array1D = NDArray[np.float64]
Array2D = NDArray[np.float64]
Array3D = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MarketParams:
    """Parámetros de mercado bajo medida neutral al riesgo (Black-Scholes-Merton).

    Attributes
    ----------
    spot : float
        Precio spot inicial del subyacente :math:`S_0 > 0`.
    rate : float
        Tipo de interés libre de riesgo continuo anualizado :math:`r`.
    volatility : float
        Volatilidad anualizada del subyacente :math:`\\sigma > 0`.
    dividend_yield : float, default=0.0
        Rentabilidad por dividendo continua anualizada :math:`q`.
    """

    spot: float
    rate: float
    volatility: float
    dividend_yield: float = 0.0


@dataclass(frozen=True, slots=True)
class OptionSpec:
    """Especificación contractual de una opción vanilla o dependiente de trayectoria.

    Attributes
    ----------
    strike : float
        Precio de ejercicio :math:`K > 0`.
    maturity : float
        Tiempo a vencimiento en años :math:`T > 0`.
    option_type : {"call", "put"}, default="call"
        Tipo de opción.
    """

    strike: float
    maturity: float
    option_type: OptionType = "call"


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Resultado estructurado de una valoración por Monte Carlo.

    Attributes
    ----------
    price : float
        Estimador insesgado del valor presente del payoff descontado.
    std_error : float
        Error estándar del estimador Monte Carlo (:math:`\\hat{\\sigma} / \\sqrt{N}`).
    conf_interval : tuple[float, float]
        Intervalo de confianza bilateral ``(lower, upper)`` al nivel solicitado.
    n_paths : int
        Número total efectivo de trayectorias simuladas.
    """

    price: float
    std_error: float
    conf_interval: tuple[float, float]
    n_paths: int


@dataclass(frozen=True, slots=True)
class Greeks:
    """Sensibilidades de primer y segundo orden de un derivado.

    Convenciones de unidades:
        - ``delta``: :math:`\\partial V / \\partial S`
        - ``gamma``: :math:`\\partial^2 V / \\partial S^2`
        - ``vega``: :math:`\\partial V / \\partial \\sigma` (por unidad absoluta de volatilidad, p. ej. 0.01 = 1% vol)
        - ``theta``: :math:`\\partial V / \\partial t = -\\partial V / \\partial T` (anualizada, por año)
        - ``rho``: :math:`\\partial V / \\partial r` (por unidad absoluta de tipo de interés)
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


@dataclass(frozen=True, slots=True)
class RiskSummary:
    """Resumen de métricas de riesgo de cola bajo convención de pérdida positiva.

    Attributes
    ----------
    confidence_level : float
        Nivel de confianza :math:`\\alpha \\in (0, 1)` (p. ej. ``0.95`` o ``0.99``).
    var : float
        Value at Risk :math:`\\text{VaR}_\\alpha` en convención de pérdida positiva.
    cvar : float
        Conditional VaR / Expected Shortfall :math:`\\text{CVaR}_\\alpha \\ge \\text{VaR}_\\alpha`.
    mean_loss : float
        Pérdida media esperada :math:`\\mathbb{E}[L]`.
    std_loss : float
        Desviación estándar muestral de la distribución de pérdidas.
    """

    confidence_level: float
    var: float
    cvar: float
    mean_loss: float
    std_loss: float
