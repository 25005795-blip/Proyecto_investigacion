"""Simulación Monte Carlo de inventario por categoría: ROP clásico vs ROP dinámico.

Política de revisión diaria (s, Q) con ventas perdidas:
  - al inicio del día llegan los pedidos de reabastecimiento programados;
  - se atiende la demanda del día (lo que no hay se pierde);
  - al final del día, si la posición de inventario (a mano + en tránsito) <= ROP_t, se pide Q_t.

ROP_t = d̂_t·L_t + z·sqrt(L_t·σ_d,t² + d̂_t²·σ_L,t²)   (demanda y lead time inciertos)

Lo ÚNICO que cambia entre políticas es (L_t, σ_L,t):
  - clasica       : media y desviación históricas de la categoría (constantes en la prueba).
  - clasica_movil : media y desviación de los pedidos ENTREGADOS en los 60 días previos
                    (sensibilidad: ¿la ganancia viene del ML o solo de actualizar parámetros?).
  - dinamica      : momentos predichos por el modelo para los pedidos comprados ese día.
El pronóstico de demanda (d̂_t, σ_d,t) y Q_t son comunes a todas las políticas, y cada réplica
usa números aleatorios comunes (misma demanda y mismos lead times reales).
"""

import numpy as np
import pandas as pd

Z_GRID = [0.0, 0.5, 1.0, 1.28, 1.65, 2.05, 2.33]
POLITICAS = ["clasica", "clasica_movil", "dinamica"]


# ----------------------------------------------------------------------------- demanda
def demanda_diaria(dfs: dict, desde="2017-01-01", hasta="2018-08-31") -> pd.DataFrame:
    """Unidades vendidas por día de compra y categoría (pedidos no cancelados ni 'unavailable')."""
    o, it, pr, tr = dfs["orders"], dfs["order_items"], dfs["products"], dfs["category_translation"]
    val = o[~o.order_status.isin(["canceled", "unavailable"])][["order_id", "order_purchase_timestamp"]]
    d = it.merge(val, on="order_id")
    cat = pr.merge(tr, on="product_category_name", how="left").set_index("product_id")
    d["categoria"] = d.product_id.map(
        cat.product_category_name_english.fillna(cat.product_category_name)).fillna("sin_categoria")
    d["fecha"] = d.order_purchase_timestamp.dt.normalize()
    d = d[(d.fecha >= desde) & (d.fecha <= hasta)]
    dias = pd.date_range(desde, hasta)
    return d.groupby(["fecha", "categoria"]).size().unstack(fill_value=0).reindex(dias, fill_value=0)


def pronostico_demanda(D: pd.DataFrame, ventana: int = 28):
    """Media y desviación de los `ventana` días que terminan en t (conocidos al cierre de t)."""
    return D.rolling(ventana, min_periods=ventana).mean(), D.rolling(ventana, min_periods=ventana).std()


# ----------------------------------------------------------------------------- lead time
def momentos_lognormal(mu, s):
    """Media y varianza (en días) de exp(N(mu, s²))."""
    m = np.exp(mu + s ** 2 / 2)
    v = (np.exp(s ** 2) - 1) * np.exp(2 * mu + s ** 2)
    return m, v


def _rolling_por_categoria(df, col_fecha, sumas: dict, dias, ventana):
    g = df.assign(_f=df[col_fecha].dt.normalize()).groupby(["categoria", "_f"])
    agg = pd.DataFrame({k: g[c].sum() if c != "_uno" else g.size() for k, c in sumas.items()})
    out = {}
    for k in sumas:
        w = agg[k].unstack(0).reindex(dias, fill_value=0).fillna(0)
        out[k] = w.rolling(ventana, min_periods=1).sum()
    return out


def lt_dinamico(ped: pd.DataFrame, dias, ventana: int = 3):
    """L_t y σ_L,t por categoría con las predicciones de los pedidos COMPRADOS en [t-ventana+1, t].

    `ped` debe tener categoria, order_purchase_timestamp, m (media predicha) y v (varianza predicha).
    La varianza es la de la mezcla: E[v] + Var[m] (un reabastecimiento se parece a un pedido
    cualquiera de esa categoría y ese día).
    """
    p = ped.assign(m2=ped.m ** 2, _uno=1)
    s = _rolling_por_categoria(p, "order_purchase_timestamp",
                               {"n": "_uno", "sm": "m", "sm2": "m2", "sv": "v"}, dias, ventana)
    n = s["n"].where(s["n"] > 0)
    L = s["sm"] / n
    var = s["sv"] / n + s["sm2"] / n - L ** 2
    return L.ffill(), np.sqrt(var.clip(lower=0)).ffill()


def lt_movil(ped: pd.DataFrame, dias, ventana: int = 60):
    """Media y desviación del lead time de los pedidos ENTREGADOS en los `ventana` días previos."""
    p = ped.assign(lt2=ped.lead_time_dias ** 2, _uno=1)
    s = _rolling_por_categoria(p, "order_delivered_customer_date",
                               {"n": "_uno", "s": "lead_time_dias", "s2": "lt2"}, dias, ventana)
    n = s["n"].where(s["n"] > 1)
    L = s["s"] / n
    var = (s["s2"] / n - L ** 2) * n / (n - 1)
    return L.ffill(), np.sqrt(var.clip(lower=0)).ffill()


def pools_lead_time(ped_eval: pd.DataFrame, categoria: str, dias, ventana: int = 3) -> list:
    """Lead times REALES de la categoría para cada día t: pedidos comprados en [t-v, t+v]."""
    x = ped_eval[ped_eval.categoria == categoria]
    f = x.order_purchase_timestamp.dt.normalize().values
    lt = x.lead_time_dias.values
    pools = []
    for t in dias:
        v = ventana
        while True:
            sel = lt[(f >= np.datetime64(t - pd.Timedelta(days=v))) & (f <= np.datetime64(t + pd.Timedelta(days=v)))]
            if len(sel) >= 5 or v > 30:
                break
            v += 2
        pools.append(np.sort(sel))
    return pools


# ----------------------------------------------------------------------------- simulación
def simular(L, sL, dhat, sdd, D, U, pools, z, q_dias, inv0, warmup, rop=None):
    """Simula R réplicas en paralelo. D: (R, H) demanda; U: (R, H) uniformes para elegir el
    lead time real del pool del día. Devuelve un dict de arrays (R,) con las métricas.
    Si se pasa `rop` (serie de H valores), se usa en lugar de la fórmula D0 (L, sL y z se ignoran)."""
    R, H = D.shape
    if rop is None:
        rop = dhat * L + z * np.sqrt(L * sdd ** 2 + dhat ** 2 * sL ** 2)
    rop = np.asarray(rop, float)
    q = np.maximum(1.0, np.ceil(dhat * q_dias))
    max_lt = int(np.ceil(max(p.max() for p in pools))) + 2
    llegadas = np.zeros((R, H + max_lt + 1))
    a_mano = np.full(R, float(inv0))
    transito = np.zeros(R)
    faltante = np.zeros((R, H))
    inv_fin = np.zeros((R, H))
    o_r, o_t0, o_t1 = [], [], []
    for t in range(H):
        lleg = llegadas[:, t]
        a_mano += lleg
        transito -= lleg
        servido = np.minimum(a_mano, D[:, t])
        faltante[:, t] = D[:, t] - servido
        a_mano -= servido
        inv_fin[:, t] = a_mano
        pide = (a_mano + transito) <= rop[t]
        if pide.any():
            rr = np.nonzero(pide)[0]
            pool = pools[t]
            lt = pool[np.minimum((U[rr, t] * len(pool)).astype(int), len(pool) - 1)]
            t1 = t + np.maximum(1, np.ceil(lt)).astype(int)
            llegadas[rr, t1] += q[t]
            transito[rr] += q[t]
            o_r.append(rr); o_t0.append(np.full(len(rr), t)); o_t1.append(t1)

    w = slice(warmup, H)
    dem = D[:, w].sum(1)
    falt = faltante[:, w].sum(1)
    quiebre = faltante > 0
    out = {"demanda": dem, "faltante": falt,
           "fill_rate": np.where(dem > 0, 1 - falt / np.maximum(dem, 1e-9), np.nan),
           "dias_quiebre": quiebre[:, w].sum(1),
           "inv_prom": inv_fin[:, w].mean(1),
           "inv_unidad_dias": inv_fin[:, w].sum(1)}
    # nivel de servicio por ciclo: pedidos emitidos tras el calentamiento y recibidos en el horizonte;
    # un ciclo "sin quiebre" no tiene días con faltante entre la emisión y la llegada.
    if o_r:
        r, t0, t1 = np.concatenate(o_r), np.concatenate(o_t0), np.concatenate(o_t1)
        cum = np.concatenate([np.zeros((R, 1)), np.cumsum(quiebre, 1)], 1)
        ok = (t0 >= warmup) & (t1 < H)
        r, t0, t1 = r[ok], t0[ok], t1[ok]
        sin_q = (cum[r, t1] - cum[r, t0 + 1]) == 0
        ciclos = np.bincount(r, minlength=R)
        ciclos_ok = np.bincount(r, weights=sin_q, minlength=R)
        n_ped = np.bincount(np.concatenate(o_r)[np.concatenate(o_t0) >= warmup], minlength=R)
    else:
        ciclos = ciclos_ok = n_ped = np.zeros(R)
    out.update({"n_pedidos": n_ped, "ciclos": ciclos, "ciclos_sin_quiebre": ciclos_ok,
                "csl": np.where(ciclos > 0, ciclos_ok / np.maximum(ciclos, 1), np.nan),
                "rop_medio": np.full(R, rop[w].mean())})
    return out


def numeros_comunes(demanda_real: np.ndarray, H: int, R: int, semilla: int, ventana: int = 3):
    """Demanda simulada (bootstrap local: día al azar dentro de ±ventana) y uniformes para el
    lead time. `demanda_real` incluye `ventana` días antes y después del horizonte."""
    rng = np.random.default_rng(semilla)
    desp = rng.integers(-ventana, ventana + 1, size=(R, H))
    base = np.arange(H)[None, :] + ventana
    D = demanda_real[np.clip(base + desp, 0, len(demanda_real) - 1)].astype(float)
    U = rng.random((R, H))
    return D, U
