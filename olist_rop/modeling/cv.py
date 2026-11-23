"""Validación cruzada temporal de la etapa 2 (pliegues definidos en olist_rop/protocolo.py).

Reglas anti-fuga aplicadas en cada pliegue:
  - Entrenamiento: pedidos COMPRADOS y ENTREGADOS antes del inicio del pliegue (purga T8).
  - Validación interna: solo lead times ya conocidos en CORTE_SELECCION (embargo de diciembre).
  - Lo que "aprende" de los datos (categorías raras, exclusión por colinealidad, dispersión
    de los residuos) se ajusta con los datos de entrenamiento de cada pliegue.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from olist_rop import protocolo as PR
from olist_rop.modeling.train import metricas_regresion

T, E = "order_purchase_timestamp", "order_delivered_customer_date"

# En la etapa 2 se usa la categoría original; la agrupación de raras ocurre dentro del pipeline
CAT_CV = ["categoria", "tipo_pago", "customer_state", "seller_state",
          "region_cliente", "region_vendedor", "ruta_region"]
MIN_FRECUENCIA = 100


# ----------------------------------------------------------------------------- pliegues
def mascaras(f: pd.DataFrame, inicio, fin, observado_hasta=None):
    inicio, fin = pd.Timestamp(inicio), pd.Timestamp(fin)
    ent = (f[T] < inicio) & (f[E] < inicio)
    ev = (f[T] >= inicio) & (f[T] < fin)
    if observado_hasta is not None:
        ev &= f[E] < pd.Timestamp(observado_hasta)
    return ent, ev


def pliegues_internos(f: pd.DataFrame):
    """Pliegues de selección de modelos (2017). Devuelve (nombre, mask_entrena, mask_valida)."""
    for n, i, fi in PR.PLIEGUES_INTERNOS:
        ent, ev = mascaras(f, i, fi, observado_hasta=PR.CORTE_SELECCION)
        yield n, ent, ev


def bloques_evaluacion(f: pd.DataFrame):
    """Bloques externos de 2018. Solo deben usarse en el paso 4 (evaluación final)."""
    for n, i, fi in PR.BLOQUES_EVALUACION:
        ent, ev = mascaras(f, i, fi)
        yield n, ent, ev


def resumen_pliegues(f: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for n, i, fi in PR.PLIEGUES_INTERNOS:
        ent, ev = mascaras(f, i, fi, observado_hasta=PR.CORTE_SELECCION)
        _, ev_todo = mascaras(f, i, fi)
        filas.append({"pliegue": n, "entrena_hasta": i, "valida": f"{i} → {fi}",
                      "n_entrena": int(ent.sum()), "n_valida": int(ev.sum()),
                      "excluidos_por_embargo": int((ev_todo & ~ev).sum()),
                      "pct_excluidos": 100 * (ev_todo & ~ev).sum() / max(ev_todo.sum(), 1),
                      "compra_max_entrena": f.loc[ent, T].max(), "entrega_max_entrena": f.loc[ent, E].max()})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- dentro del pliegue
def conjunto_lineal(f_ent: pd.DataFrame, num: list, objetivo: str = "y_log", umbral: float = .8):
    """Excluye, de cada par con |ρ| >= umbral, la variable menos correlacionada con el objetivo.
    Se calcula con los datos de entrenamiento del pliegue."""
    c = f_ent[num + [objetivo]].corr(method="spearman")
    rel = c[objetivo].drop(objetivo).abs()
    pares = c.drop(index=objetivo, columns=objetivo).where(
        np.triu(np.ones((len(num), len(num)), bool), 1)).stack()
    pares = pares[pares.abs() >= umbral].sort_values(key=abs, ascending=False)
    fuera = set()
    for (a, b), _ in pares.items():
        if a in fuera or b in fuera:
            continue
        fuera.add(a if rel[a] < rel[b] else b)
    return [x for x in num if x not in fuera], sorted(fuera)


def sigma_residual(crear_pipe, f: pd.DataFrame, ent: pd.Series, cols: list,
                   objetivo: str = "y_log", dias: int = 60) -> float:
    """Dispersión (log) de los errores FUERA DE MUESTRA dentro del entrenamiento: se ajusta con
    lo entregado antes de (fin − dias) y se mide en los últimos `dias` del entrenamiento."""
    fin = f.loc[ent, T].max()
    corte = fin - pd.Timedelta(days=dias)
    sub = ent & (f[T] < corte) & (f[E] < corte)
    hold = ent & (f[T] >= corte)
    pipe = crear_pipe().fit(f.loc[sub, cols], f.loc[sub, objetivo])
    r = f.loc[hold, objetivo] - pipe.predict(f.loc[hold, cols])
    return float(r.std())


# ----------------------------------------------------------------------------- métricas
def perdida_pinball(y, q, tau: float) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def metricas_distribucion(y_dias, mu_log, sigma_log, taus=PR.CUANTILES_PERDIDA) -> dict:
    """Pérdida pinball (días) en cada τ, cobertura de intervalos y métricas de la mediana."""
    y = np.asarray(y_dias, float)
    mu, s = np.asarray(mu_log, float), np.broadcast_to(np.asarray(sigma_log, float), y.shape)
    out = {f"pinball_{int(t * 100)}": perdida_pinball(y, np.exp(mu + norm.ppf(t) * s), t) for t in taus}
    out["pinball_medio"] = float(np.mean([out[f"pinball_{int(t * 100)}"] for t in taus]))
    for nivel in (.8, .9):
        zq = norm.ppf(.5 + nivel / 2)
        out[f"cobertura_{int(nivel * 100)}"] = float(np.mean((np.log(y) >= mu - zq * s) & (np.log(y) <= mu + zq * s)))
    out.update(metricas_regresion(y, np.exp(mu)))
    return out
