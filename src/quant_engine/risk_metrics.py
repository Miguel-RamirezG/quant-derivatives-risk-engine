r"""Métricas de riesgo de mercado (VaR, CVaR/ES) y Griegas por diferencias finitas.

Bloque 4 del motor cuantitativo:
    - Cálculo de VaR y CVaR / Expected Shortfall bajo **convención de pérdida positiva**.
    - Agregación de P&L de cartera a partir de trayectorias simuladas multi-activo.
    - Estimación numérica de Griegas (Delta, Gamma, Vega, Theta, Rho) mediante
      diferencias finitas centrales.

Convención de signos obligatoria:
    Si ``pnl`` representa ganancias y pérdidas (valores negativos = pérdidas),
    la pérdida asociada es :math:`L = -\text{PnL}`. Bajo esta convención:
    .. math::
        \text{VaR}_\alpha(L) = \inf \{x \in \mathbb{R} : \mathbb{P}(L \le x) \ge \alpha\},
        \qquad
        \text{CVaR}_\alpha(L) = \mathbb{E}[L \mid L \ge \text{VaR}_\alpha(L)],
    cumpliéndose siempre la coherencia de colas :math:`\text{CVaR}_\alpha \ge \text{VaR}_\alpha`.
"""

from __future__ import annotations

from collections.abc import Callable

from quant_engine.types import Array1D, Array3D, Greeks, OptionType, RiskSummary


def portfolio_pnl_from_paths(
    paths: Array3D,
    weights: Array1D,
    initial_value: float = 1.0,
) -> Array1D:
    r"""Calcula la distribución de P&L terminal de una cartera a partir de trayectorias multi-activo.

    Dadas trayectorias simuladas ``paths`` de forma ``(n_paths, n_steps + 1, d)``
    y pesos iniciales ``weights`` de forma ``(d,)`` con :math:`\sum_k w_k = 1`:
    .. math::
        R_T^{(i, k)} = \frac{S_T^{(i, k)} - S_0^{(i, k)}}{S_0^{(i, k)}},
        \qquad
        \text{PnL}_T^{(i)} = V_0 \sum_{k=1}^{d} w_k R_T^{(i, k)}.

    Parameters
    ----------
    paths : Array3D
        Trayectorias simuladas de forma ``(n_paths, n_steps + 1, d)``.
    weights : Array1D
        Vector de pesos de cartera de forma ``(d,)`` (suman 1 dentro de tolerancia numérica).
    initial_value : float, default=1.0
        Valor nocional o de mercado inicial de la cartera :math:`V_0 > 0`.

    Returns
    -------
    Array1D
        Vector 1D ``float64`` de P&L terminal de forma ``(n_paths,)``.

    Raises
    ------
    ValueError
        Si ``paths`` no es 3D, las dimensiones de ``weights`` no coinciden con ``d``,
        ``initial_value <= 0`` o los pesos no suman 1.
    """
    raise NotImplementedError("Pendiente: calcular distribución de P&L terminal de la cartera.")


def historical_var(
    pnl: Array1D,
    confidence_level: float = 0.95,
) -> float:
    r"""Calcula el Value at Risk empírico (histórico o Monte Carlo) en convención de pérdida positiva.

    Con :math:`L = -\text{PnL}` y nivel de confianza :math:`\alpha \in (0, 1)`:
    .. math::
        \text{VaR}_\alpha = \text{Quantile}_\alpha(L).

    Parameters
    ----------
    pnl : Array1D
        Vector 1D de observaciones de P&L o retornos (negativo = pérdida).
    confidence_level : float, default=0.95
        Nivel de confianza :math:`\alpha \in (0, 1)` (p. ej. ``0.95`` o ``0.99``).

    Returns
    -------
    float
        :math:`\text{VaR}_\alpha` escalar en convención de pérdida positiva.

    Raises
    ------
    ValueError
        Si ``pnl`` está vacío, contiene ``NaN``/``Inf`` o ``confidence_level`` no está en ``(0, 1)``.
    """
    raise NotImplementedError("Pendiente: implementar cálculo de VaR empírico.")


def historical_cvar(
    pnl: Array1D,
    confidence_level: float = 0.95,
) -> float:
    r"""Calcula el Conditional VaR / Expected Shortfall empírico en convención de pérdida positiva.

    Con :math:`L = -\text{PnL}` y :math:`\text{VaR}_\alpha = \text{Quantile}_\alpha(L)`:
    .. math::
        \text{CVaR}_\alpha = \mathbb{E}\left[L \mid L \ge \text{VaR}_\alpha\right].

    Invariante de coherencia esperado: :math:`\text{CVaR}_\alpha \ge \text{VaR}_\alpha`.

    Parameters
    ----------
    pnl : Array1D
        Vector 1D de observaciones de P&L o retornos (negativo = pérdida).
    confidence_level : float, default=0.95
        Nivel de confianza :math:`\alpha \in (0, 1)` (p. ej. ``0.95`` o ``0.99``).

    Returns
    -------
    float
        :math:`\text{CVaR}_\alpha` (Expected Shortfall) escalar en convención de pérdida positiva.

    Raises
    ------
    ValueError
        Si ``pnl`` está vacío, contiene ``NaN``/``Inf`` o ``confidence_level`` no está en ``(0, 1)``.
    """
    raise NotImplementedError("Pendiente: implementar cálculo de CVaR / Expected Shortfall.")


def summarize_risk(
    pnl: Array1D,
    confidence_level: float = 0.95,
) -> RiskSummary:
    r"""Agrega VaR, CVaR y momentos básicos de pérdidas en un contrato :class:`RiskSummary`.

    Parameters
    ----------
    pnl : Array1D
        Vector 1D de P&L o retornos.
    confidence_level : float, default=0.95
        Nivel de confianza :math:`\alpha \in (0, 1)`.

    Returns
    -------
    RiskSummary
        Resumen estructurado con ``confidence_level``, ``var``, ``cvar``, ``mean_loss`` y ``std_loss``.
    """
    raise NotImplementedError("Pendiente: construir RiskSummary a partir de VaR, CVaR y momentos.")


def finite_difference_greeks(
    pricer: Callable[..., float],
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    bump_spot: float = 1e-2,
    bump_vol: float = 1e-4,
    bump_rate: float = 1e-4,
    bump_time: float = 1.0 / 365.0,
) -> Greeks:
    r"""Estima las Griegas mediante diferencias finitas centrales (bump-and-revalue).

    Esquema numérico esperado (error de truncamiento :math:`\mathcal{O}(h^2)`):
    .. math::
        \Delta &\approx \frac{V(S + h_S) - V(S - h_S)}{2 h_S}, \\
        \Gamma &\approx \frac{V(S + h_S) - 2 V(S) + V(S - h_S)}{h_S^2}, \\
        \mathcal{V} &\approx \frac{V(\sigma + h_\sigma) - V(\sigma - h_\sigma)}{2 h_\sigma}, \\
        \rho &\approx \frac{V(r + h_r) - V(r - h_r)}{2 h_r}, \\
        \Theta &\approx -\frac{V(T + h_T) - V(T - h_T)}{2 h_T}
        \quad (\text{o diferencia hacia atrás si } T \le h_T).

    Nota para pricers Monte Carlo:
        Si ``pricer`` es estocástico, conviene fijar la misma semilla en todas las
        evaluaciones (*Common Random Numbers*, CRN) para evitar explosión de varianza,
        especialmente en :math:`\Gamma`.

    Parameters
    ----------
    pricer : Callable[..., float]
        Función de valoración compatible con los argumentos nominales
        ``(spot, strike, maturity, rate, volatility, option_type, dividend_yield)``.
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
        Tipo de opción.
    dividend_yield : float, default=0.0
        Rentabilidad por dividendo continua :math:`q`.
    bump_spot : float, default=1e-2
        Perturbación absoluta en spot :math:`h_S > 0`.
    bump_vol : float, default=1e-4
        Perturbación absoluta en volatilidad :math:`h_\sigma > 0`.
    bump_rate : float, default=1e-4
        Perturbación absoluta en tipo libre de riesgo :math:`h_r > 0`.
    bump_time : float, default=1/365
        Perturbación en tiempo a vencimiento :math:`h_T > 0` (en años).

    Returns
    -------
    Greeks
        Instancia inmutable con las sensibilidades aproximadas.

    Raises
    ------
    ValueError
        Si algún bump es no positivo o produce parámetros fuera de dominio
        (p. ej. ``spot - bump_spot <= 0`` o ``volatility - bump_vol <= 0``).
    """
    raise NotImplementedError("Pendiente: implementar Griegas por diferencias finitas centrales.")
