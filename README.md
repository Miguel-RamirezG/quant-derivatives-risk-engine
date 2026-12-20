# quant-derivatives-risk-engine

Motor modular en Python para **integración numérica**, **valoración de derivados** (analítica y Monte Carlo), **simulación multi-activo correlacionada** y **gestión de riesgos de mercado** (VaR, CVaR / Expected Shortfall y Griegas).

## Arquitectura del repositorio

```text
quant-derivatives-risk-engine/
├── pyproject.toml              # Empaquetado editable (src-layout) y configuración de pytest
├── requirements.txt            # Dependencias reproducibles del entorno
├── src/
│   └── quant_engine/
│       ├── __init__.py         # API pública del paquete
│       ├── types.py            # Contratos de datos tipados (dataclasses / Literal)
│       ├── quadrature.py       # Cuadratura compuesta del trapecio y Gauss-Legendre
│       ├── analytical.py       # Black-Scholes cerrado y Griegas analíticas
│       ├── monte_carlo.py      # GBM univariante, Cholesky multi-activo, Europeas y Asiáticas
│       └── risk_metrics.py     # VaR, CVaR (Expected Shortfall) y Griegas por diferencias finitas
├── tests/
│   ├── conftest.py             # Fixtures compartidos y parámetros de mercado estándar
│   ├── test_engine.py          # Smoke tests de importación y validación cruzada de integración
│   ├── test_quadrature.py      # Invariantes de cuadratura numérica
│   ├── test_analytical.py      # Paridad put-call, límites y Griegas analíticas
│   ├── test_monte_carlo.py     # Descomposición de Cholesky, reproducibilidad y convergencia MC
│   └── test_risk_metrics.py    # Coherencia CVaR >= VaR y Griegas por diferencias finitas
└── examples/
    └── run_full_demo.py        # Script de demostración end-to-end y visualización
```

## Bloques técnicos

1. **Integración numérica (`quadrature.py`):** Regla compuesta del trapecio y cuadratura de Gauss-Legendre en intervalos arbitrarios $[a, b]$.
2. **Pricing de derivados (`analytical.py`, `monte_carlo.py`):** Opciones Europeas (fórmula cerrada de Black-Scholes-Merton y simulación Monte Carlo) y opciones Asiáticas (media aritmética y geométrica).
3. **Simulación multi-activo (`monte_carlo.py`):** Generación de trayectorias de Movimiento Browniano Geométrico (GBM) correlacionadas mediante descomposición de Cholesky ($\Sigma = L L^\top$) con generadores `np.random.Generator` reproducibles.
4. **Riesgo y sensibilidades (`risk_metrics.py`):** Cálculo de $\text{VaR}_\alpha$ y $\text{CVaR}_\alpha$ (Expected Shortfall) bajo convención explícita de pérdida positiva, junto con Griegas de primer y segundo orden por diferencias finitas centrales.

## Instalación (entorno local)

```powershell
# Crear y activar el entorno virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Instalar en modo editable con dependencias de desarrollo
python -m pip install -e ".[dev]"
```

## Ejecución de tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
