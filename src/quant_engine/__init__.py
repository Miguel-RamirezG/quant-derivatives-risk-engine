"""API pública de ``quant_engine``.

Re-exporta los contratos de datos y las funciones principales de los cuatro
bloques del motor: integración numérica, valoración analítica, simulación y
pricing Monte Carlo, y métricas de riesgo / Griegas.
"""

from quant_engine.analytical import (
    black_scholes_d1_d2,
    black_scholes_greeks,
    black_scholes_price,
)
from quant_engine.monte_carlo import (
    cholesky_factor,
    price_asian_mc,
    price_european_mc,
    simulate_correlated_gbm_paths,
    simulate_gbm_paths,
)
from quant_engine.quadrature import (
    composite_trapezoid,
    gauss_legendre,
)
from quant_engine.risk_metrics import (
    finite_difference_greeks,
    historical_cvar,
    historical_var,
    portfolio_pnl_from_paths,
    summarize_risk,
)
from quant_engine.types import (
    AverageType,
    Greeks,
    MarketParams,
    MonteCarloResult,
    OptionSpec,
    OptionType,
    RiskSummary,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AverageType",
    "Greeks",
    "MarketParams",
    "MonteCarloResult",
    "OptionSpec",
    "OptionType",
    "RiskSummary",
    "black_scholes_d1_d2",
    "black_scholes_greeks",
    "black_scholes_price",
    "cholesky_factor",
    "composite_trapezoid",
    "finite_difference_greeks",
    "gauss_legendre",
    "historical_cvar",
    "historical_var",
    "portfolio_pnl_from_paths",
    "price_asian_mc",
    "price_european_mc",
    "simulate_correlated_gbm_paths",
    "simulate_gbm_paths",
    "summarize_risk",
]
