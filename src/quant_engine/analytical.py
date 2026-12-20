"""Valoración analítica y Griegas cerradas bajo Black-Scholes-Merton.

Bloque 2 (referencia analítica):
    Sirve tanto para pricing exacto de opciones Europeas como de oráculo de
    validación cruzada para Monte Carlo y Griegas por diferencias finitas.
"""

from __future__ import annotations

from quant_engine.types import Greeks, OptionType


def black_scholes_d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    r"""Calcula los factores estandarizados :math:`(d_1, d_2)` de Black-Scholes-Merton.

    Fórmulas esperadas:
    .. math::
        d_1 = \frac{\ln(S_0 / K) + \left(r - q + \frac{1}{2}\sigma^2\right) T}{\sigma\sqrt{T}},
        \qquad
        d_2 = d_1 - \sigma\sqrt{T}.

    Parameters
    ----------
    spot : float
        Precio spot inicial :math:`S_0 > 0`.
    strike : float
        Precio de ejercicio :math:`K > 0`.
    maturity : float
        Tiempo a vencimiento en años :math:`T > 0`.
    rate : float
        Tipo libre de riesgo continuo anualizado :math:`r`.
    volatility : float
        Volatilidad anualizada :math:`\sigma > 0`.
    dividend_yield : float, default=0.0
        Rentabilidad por dividendo continua anualizada :math:`q`.

    Returns
    -------
    tuple[float, float]
        Par ``(d1, d2)`` en precisión ``float``.

    Raises
    ------
    ValueError
        Si ``spot <= 0``, ``strike <= 0``, ``maturity <= 0`` o ``volatility <= 0``.
    """
    raise NotImplementedError("Pendiente: validar dominio y calcular (d1, d2) de Black-Scholes.")


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> float:
    r"""Calcula el precio cerrado de una opción Europea bajo Black-Scholes-Merton.

    Fórmulas esperadas:
    .. math::
        C &= S_0 e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2), \\
        P &= K e^{-rT}\Phi(-d_2) - S_0 e^{-qT}\Phi(-d_1),

    donde :math:`\Phi(\cdot)` es la CDF de una normal estándar
    (``scipy.stats.norm.cdf``). Debe satisfacer la paridad Put-Call:
    :math:`C - P = S_0 e^{-qT} - K e^{-rT}`.

    Parameters
    ----------
    spot : float
        Precio spot inicial :math:`S_0 > 0`.
    strike : float
        Precio de ejercicio :math:`K > 0`.
    maturity : float
        Tiempo a vencimiento en años :math:`T > 0`.
    rate : float
        Tipo libre de riesgo continuo anualizado :math:`r`.
    volatility : float
        Volatilidad anualizada :math:`\sigma > 0`.
    option_type : {"call", "put"}, default="call"
        Tipo de opción Europea.
    dividend_yield : float, default=0.0
        Rentabilidad por dividendo continua anualizada :math:`q`.

    Returns
    -------
    float
        Precio teórico no negativo de la opción.

    Raises
    ------
    ValueError
        Si algún parámetro de dominio es inválido o ``option_type`` no es ``"call"`` ni ``"put"``.
    """
    raise NotImplementedError("Pendiente: implementar fórmula cerrada de Black-Scholes-Merton.")


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> Greeks:
    r"""Calcula las Griegas analíticas de una opción Europea bajo Black-Scholes-Merton.

    Fórmulas esperadas (con :math:`\phi(\cdot)` densidad normal estándar):
    .. math::
        \Delta_{\text{call}} &= e^{-qT}\Phi(d_1), \qquad
        \Delta_{\text{put}} = e^{-qT}(\Phi(d_1) - 1), \\
        \Gamma &= \frac{e^{-qT}\phi(d_1)}{S_0 \sigma \sqrt{T}}, \\
        \mathcal{V} &= S_0 e^{-qT}\phi(d_1)\sqrt{T}, \\
        \Theta_{\text{call}} &= -\frac{S_0 e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}}
                                - r K e^{-rT}\Phi(d_2) + q S_0 e^{-qT}\Phi(d_1), \\
        \Theta_{\text{put}} &= -\frac{S_0 e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}}
                               + r K e^{-rT}\Phi(-d_2) - q S_0 e^{-qT}\Phi(-d_1), \\
        \rho_{\text{call}} &= K T e^{-rT}\Phi(d_2), \qquad
        \rho_{\text{put}} = -K T e^{-rT}\Phi(-d_2).

    Parameters
    ----------
    spot : float
        Precio spot inicial :math:`S_0 > 0`.
    strike : float
        Precio de ejercicio :math:`K > 0`.
    maturity : float
        Tiempo a vencimiento en años :math:`T > 0`.
    rate : float
        Tipo libre de riesgo continuo anualizado :math:`r`.
    volatility : float
        Volatilidad anualizada :math:`\sigma > 0`.
    option_type : {"call", "put"}, default="call"
        Tipo de opción Europea.
    dividend_yield : float, default=0.0
        Rentabilidad por dividendo continua anualizada :math:`q`.

    Returns
    -------
    Greeks
        Instancia inmutable con ``delta``, ``gamma``, ``vega``, ``theta`` y ``rho``.

    Raises
    ------
    ValueError
        Si algún parámetro de dominio es inválido o ``option_type`` no es reconocido.
    """
    raise NotImplementedError("Pendiente: implementar Griegas analíticas de Black-Scholes-Merton.")
