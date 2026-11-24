"""Variantes del punto de reorden (paso 3 del protocolo) y métrica Inv95.

Fórmulas (lo que cambia entre políticas es de dónde salen L_t y σ_L,t):
  - D0: ROP = d̂·L + z·sqrt(L·σ_d² + d̂²·σ_L²)                         (fórmula de la etapa 1)
  - D1: ROP = cuantil Φ(z) de la demanda durante el lead time, con
        L ~ log-normal (mismos momentos L, σ_L) y demanda en L ~ Normal(d̂·L, σ_d·sqrt(L)) truncada en 0.
        Captura la cola derecha del lead time, que D0 trata como simétrica.
Modificadores de las entradas (L_t, σ_L,t):
  - D3: suavizado asimétrico: sube rápido (α = 0.5) y baja lento (α = 0.1, vida media ≈ 6.6 días).
  - D4: piso de σ_L,t = 70 % de la desviación de los lead times entregados en los 60 días previos.
Las combinaciones aplican los modificadores y después la fórmula.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from olist_rop import protocolo as PR
from olist_rop import simulation as sim

T, E = "order_purchase_timestamp", "order_delivered_customer_date"

# variante -> (fórmula, suavizado D3, piso D4)
VARIANTES = {"D0": ("D0", False, False), "D1": ("D1", False, False), "D3": ("D0", True, False),
             "D4": ("D0", False, True), "D1+D3": ("D1", True, False), "D1+D4": ("D1", False, True),
             "D3+D4": ("D0", True, True)}
# orden de simplicidad para desempatar (menos piezas = más simple)
COMPLEJIDAD = {"D0": 0, "D3": 1, "D4": 1, "D1": 2, "D3+D4": 2, "D1+D3": 3, "D1+D4": 3}
ALFA_SUBE, ALFA_BAJA, PISO_SIGMA = 0.5, 0.1, 0.7
N_SORTEOS = 4000


# ----------------------------------------------------------------------------- modificadores
def suavizado_asimetrico(x: pd.DataFrame, sube: float = ALFA_SUBE, baja: float = ALFA_BAJA) -> pd.DataFrame:
    """Suavizado exponencial por columna con α distinto al subir y al bajar."""
    v = x.to_numpy(float).copy()
    for i in range(1, len(v)):
        prev, cur = v[i - 1], v[i]
        a = np.where(cur > prev, sube, baja)
        v[i] = np.where(np.isnan(cur), prev, np.where(np.isnan(prev), cur, prev + a * (cur - prev)))
    return pd.DataFrame(v, index=x.index, columns=x.columns)


def entradas_variante(L, sL, sL_movil, variante: str):
    """Aplica D3/D4 a los DataFrames (días × categorías) de L y σ_L. Devuelve (fórmula, L, σ_L)."""
    formula, d3, d4 = VARIANTES[variante]
    if d3:
        L, sL = suavizado_asimetrico(L), suavizado_asimetrico(sL)
    if d4:
        sL = np.maximum(sL, PISO_SIGMA * sL_movil.reindex_like(sL))
    return formula, L, sL


# ----------------------------------------------------------------------------- fórmulas
def sorteos(semilla: int = 0, n: int = N_SORTEOS):
    """Normales estándar fijas (comunes a todas las políticas, días y categorías)."""
    rng = np.random.default_rng(semilla)
    return rng.standard_normal(n), rng.standard_normal(n)


def rop_d0(dhat, sdd, L, sL, z):
    return dhat * L + z * np.sqrt(L * sdd ** 2 + dhat ** 2 * sL ** 2)


def rop_d1(dhat, sdd, L, sL, z_grid, eps):
    """Cuantiles Φ(z) de la demanda durante el lead time. Devuelve array (len(z_grid), H)."""
    dhat, sdd, L, sL = (np.asarray(a, float) for a in (dhat, sdd, L, sL))
    s2 = np.log1p((sL / L) ** 2)
    m = np.log(L) - s2 / 2
    e1, e2 = eps
    Ls = np.exp(m[:, None] + np.sqrt(s2)[:, None] * e1[None, :])
    DL = np.maximum(0.0, dhat[:, None] * Ls + sdd[:, None] * np.sqrt(Ls) * e2[None, :])
    return np.quantile(DL, norm.cdf(np.asarray(z_grid)), axis=1)


def rop_series(formula, dhat, sdd, L, sL, z_grid, eps):
    """ROP para cada z de la grilla. Devuelve dict z -> array (H,)."""
    if formula == "D0":
        return {z: rop_d0(dhat, sdd, L, sL, z) for z in z_grid}
    q = rop_d1(dhat, sdd, L, sL, z_grid, eps)
    return {z: q[i] for i, z in enumerate(z_grid)}


# ----------------------------------------------------------------------------- métrica principal
def _cruce(z, csl, objetivo):
    """Orden por z y posición (k, w) donde el servicio monótono cruza `objetivo`; None si no llega."""
    o = np.argsort(z)
    c = np.maximum.accumulate(np.nan_to_num(np.asarray(csl, float)[o]))
    if c[-1] < objetivo:
        return o, None
    k = int(np.argmax(c >= objetivo))
    if k == 0:
        return o, (0, 0.0)
    return o, (k, (objetivo - c[k - 1]) / (c[k] - c[k - 1]))


def _interp(v, kw):
    k, w = kw
    return float(v[0]) if k == 0 else float(v[k - 1] + w * (v[k] - v[k - 1]))


def inv_para_servicio(z, inv, csl, objetivo: float = PR.OBJETIVO_SERVICIO) -> float:
    """Inventario promedio con el que la curva (inventario, servicio) — ordenada por z, con
    el servicio forzado monótono — alcanza `objetivo`. NaN si no lo alcanza con el z máximo."""
    o, kw = _cruce(z, csl, objetivo)
    if kw is None:
        return np.nan
    return _interp(np.maximum.accumulate(np.asarray(inv, float)[o]), kw)


def metrica_en_servicio(z, csl, valores, objetivo: float = PR.OBJETIVO_SERVICIO) -> float:
    """Valor de otra métrica (quiebres, fill rate, ...) en el punto donde se alcanza `objetivo`."""
    o, kw = _cruce(z, csl, objetivo)
    return np.nan if kw is None else _interp(np.asarray(valores, float)[o], kw)


def z_para_servicio(z, csl, objetivo: float = PR.OBJETIVO_SERVICIO) -> float:
    """z que alcanza `objetivo` en la curva (interpolado); el z máximo si no se alcanza."""
    o, kw = _cruce(z, csl, objetivo)
    zs = np.asarray(z, float)[o]
    return float(zs[-1]) if kw is None else _interp(zs, kw)


# ----------------------------------------------------------------------------- insumos por periodo
def predicciones_periodo(f, modelo, inicio, fin, previos: int = 7) -> pd.DataFrame:
    """Distribución predicha (momentos en días) de los pedidos comprados en [inicio − previos, fin).
    `modelo` debe tener predict_dist(f, idx) -> (mu_log, sigma_log)."""
    ini = pd.Timestamp(inicio) - pd.Timedelta(days=previos)
    idx = f.index[(f[T] >= ini) & (f[T] < pd.Timestamp(fin))]
    mu, s = modelo.predict_dist(f, idx)
    p = f.loc[idx, ["categoria", T]].copy()
    p["mu"], p["s"] = np.asarray(mu, float), np.asarray(s, float)
    p["m"], p["v"] = sim.momentos_lognormal(p.mu, p.s)
    return p


class Regla:
    """Regla "plazo prometido × razón" (línea base del paso 1) con la interfaz de un candidato."""

    def fit(self, f, ent, inicio=None):
        y = f.loc[ent, "lead_time_dias"]
        self.razon = float((y / f.loc[ent, "plazo_prometido_dias"]).median())
        self.sigma = float((np.log(y) - np.log(f.loc[ent, "plazo_prometido_dias"] * self.razon)).std())
        return self

    def predict_dist(self, f, idx):
        mu = np.log(f.loc[idx, "plazo_prometido_dias"].to_numpy(float) * self.razon)
        return mu, np.full(len(mu), self.sigma)
