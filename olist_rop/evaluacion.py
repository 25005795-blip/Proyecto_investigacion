"""Paso 4 del protocolo: evaluación final en los bloques de 2018 y pruebas de la H1.

Unidades: una columna `unidad` en la tabla de pedidos y una matriz de demanda (días × unidad).
Así el mismo código sirve para categorías (principal) y para categoría × región (sensibilidad).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from olist_rop import politicas as pol
from olist_rop import protocolo as PR
from olist_rop import simulation as sim

T, E = "order_purchase_timestamp", "order_delivered_customer_date"
METRICAS = ["csl", "fill_rate", "inv_prom", "inv_dias", "dias_quiebre", "n_pedidos", "faltante", "inv_unidad_dias"]


# ----------------------------------------------------------------------------- unidades
def region_vendedor(estado: pd.Series) -> pd.Series:
    return np.where(estado == "SP", "SP", "resto")


def demanda_categoria_region(dfs: dict, desde="2017-01-01", hasta="2018-08-31") -> pd.DataFrame:
    """Unidades vendidas por día y 'categoria|region del vendedor' (SP / resto)."""
    o, it, pr, tr, se = (dfs[k] for k in ["orders", "order_items", "products", "category_translation", "sellers"])
    val = o[~o.order_status.isin(["canceled", "unavailable"])][["order_id", T]]
    d = it.merge(val, on="order_id").merge(se[["seller_id", "seller_state"]], on="seller_id", how="left")
    cat = pr.merge(tr, on="product_category_name", how="left").set_index("product_id")
    d["categoria"] = d.product_id.map(cat.product_category_name_english.fillna(cat.product_category_name)).fillna("sin_categoria")
    d["unidad"] = d.categoria + "|" + region_vendedor(d.seller_state)
    d["fecha"] = d[T].dt.normalize()
    d = d[(d.fecha >= desde) & (d.fecha <= hasta)]
    return d.groupby(["fecha", "unidad"]).size().unstack(fill_value=0).reindex(pd.date_range(desde, hasta), fill_value=0)


# ----------------------------------------------------------------------------- insumos
def entradas_lead_time(f, pred, unidades, ini, dias_ext, L_mov, sL_mov):
    """(L, σ_L) días × unidad para cada fuente: clásica, clásica móvil y dinámica.
    `f` y `pred` deben tener la columna `unidad`."""
    p = pred[pred.unidad.isin(unidades)].assign(categoria=lambda x: x.unidad)
    L, sL = sim.lt_dinamico(p, dias_ext, ventana=3)
    hist = f[(f[E] < ini) & f.unidad.isin(unidades)].groupby("unidad").lead_time_dias.agg(["mean", "std"])
    cls = (pd.DataFrame({u: hist.loc[u, "mean"] for u in unidades}, index=dias_ext),
           pd.DataFrame({u: hist.loc[u, "std"] for u in unidades}, index=dias_ext))
    return {"dinamica": (L.reindex(columns=unidades), sL.reindex(columns=unidades)),
            "clasica": cls,
            "clasica_movil": (L_mov.reindex(index=dias_ext, columns=unidades), sL_mov.reindex(index=dias_ext, columns=unidades))}


def simular_bloque(LT, variante_dinamica, D_all, dhat_all, sdd_all, pools, DIAS, unidades, q, z_grid,
                   semilla, eps, R=PR.REPLICAS, warm=PR.CALENTAMIENTO_DIAS, vent=PR.VENTANA_BOOTSTRAP,
                   z_extra=None):
    """Simula clásica (D0), clásica móvil (D0) y dinámica (variante congelada) para cada unidad.
    `z_extra`: dict (unidad, politica) -> z calibrado, que se simula además de la grilla."""
    politicas = {"clasica": pol.entradas_variante(*LT["clasica"], LT["clasica_movil"][1], "D0"),
                 "clasica_movil": pol.entradas_variante(*LT["clasica_movil"], LT["clasica_movil"][1], "D0"),
                 "dinamica": pol.entradas_variante(*LT["dinamica"], LT["clasica_movil"][1], variante_dinamica)}
    H, filas = len(DIAS), []
    for j, u in enumerate(unidades):
        ext = pd.date_range(DIAS[0] - pd.Timedelta(days=vent), DIAS[-1] + pd.Timedelta(days=vent))
        Dm, U = sim.numeros_comunes(D_all.loc[ext, u].values, H, R, semilla=semilla + j, ventana=vent)
        dh, sd = dhat_all.loc[DIAS, u].values, sdd_all.loc[DIAS, u].values
        inv0, dem_media = np.ceil(dh[0] * (q + 10)), dh[warm:].mean()
        for nombre, (formula, L, sL) in politicas.items():
            Lc, sLc = L.loc[DIAS, u].values, sL.loc[DIAS, u].values
            zs = list(z_grid)
            zc = None if z_extra is None else z_extra.get((u, nombre))
            if zc is not None:
                zs.append(zc)
            rops = pol.rop_series(formula, dh, sd, Lc, sLc, zs, eps)
            for i, z in enumerate(zs):
                o = sim.simular(Lc, sLc, dh, sd, Dm, U, pools[u], z, q, inv0, warm, rop=rops[z])
                filas.append({"unidad": u, "politica": nombre, "z": z, "calibrado": zc is not None and i == len(zs) - 1,
                              "csl": np.nanmean(o["csl"]), "fill_rate": np.nanmean(o["fill_rate"]),
                              "inv_prom": o["inv_prom"].mean(), "inv_dias": o["inv_prom"].mean() / dem_media,
                              "dias_quiebre": o["dias_quiebre"].mean(), "n_pedidos": o["n_pedidos"].mean(),
                              "faltante": o["faltante"].mean(), "inv_unidad_dias": o["inv_unidad_dias"].mean()})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- métricas
def curvas_servicio(res: pd.DataFrame, claves=("bloque", "q", "unidad", "politica")) -> pd.DataFrame:
    """Inv90/95/98 y quiebres / fill rate en el punto del 95 %, por curva (solo la grilla de z)."""
    g = res[~res.calibrado]
    filas = []
    for k, x in g.groupby(list(claves)):
        z, c = x.z.values, x.csl.values
        filas.append(dict(zip(claves, k)) | {
            "inv90": pol.inv_para_servicio(z, x.inv_prom.values, c, .90),
            "inv95": pol.inv_para_servicio(z, x.inv_prom.values, c, .95),
            "inv98": pol.inv_para_servicio(z, x.inv_prom.values, c, .98),
            "quiebre95": pol.metrica_en_servicio(z, c, x.dias_quiebre.values, .95),
            "fill95": pol.metrica_en_servicio(z, c, x.fill_rate.values, .95),
            "z95": pol.z_para_servicio(z, c, .95)})
    return pd.DataFrame(filas)


def reduccion(cur: pd.DataFrame, columna="inv95", base="clasica", politica="dinamica",
              claves=("bloque", "q", "unidad")) -> pd.DataFrame:
    """Reducción (%) de `politica` frente a `base`. Reglas del protocolo: si la base no llega,
    se excluye; si la política no llega, se le asigna la peor reducción observada."""
    p = cur.pivot_table(index=list(claves), columns="politica", values=columna, dropna=False)
    d = pd.DataFrame({"base": p[base], "pol": p[politica]}).reset_index()
    d["red"] = 100 * (d.base - d.pol) / d.base
    d["excluida"] = d.base.isna()
    d["no_alcanza"] = d.pol.isna() & ~d.excluida
    peor = d.loc[~d.excluida & ~d.no_alcanza, "red"].min()
    d.loc[d.no_alcanza, "red"] = peor
    return d


# ----------------------------------------------------------------------------- pruebas
def modelo_mixto(d: pd.DataFrame, efecto_bloque: bool = False) -> dict:
    """Reducción ~ 1 + (1 | unidad), unilateral (H1: intercepto > 0).
    Con efecto_bloque, el bloque entra como efecto fijo con codificación de suma (intercepto = media)."""
    d = d[~d.excluida].copy()
    formula = "red ~ C(bloque, Sum)" if efecto_bloque and d.bloque.nunique() > 1 else "red ~ 1"
    m = smf.mixedlm(formula, d, groups=d["unidad"]).fit(reml=True)
    b, se = float(m.params["Intercept"]), float(m.bse["Intercept"])
    zt = b / se
    return {"n_obs": len(d), "n_unidades": d.unidad.nunique(), "estimacion": b, "ee": se,
            "ic95_inf": b - 1.96 * se, "ic95_sup": b + 1.96 * se, "z": zt, "p_unilateral": float(norm.sf(zt)),
            "var_unidad": float(m.cov_re.iloc[0, 0]) if m.cov_re.size else np.nan}


def bootstrap_unidades(d: pd.DataFrame, B: int = 5000, semilla: int = 0) -> tuple:
    """IC 95 % de la reducción media remuestreando unidades (promedio por unidad)."""
    m = d[~d.excluida].groupby("unidad").red.mean().values
    rng = np.random.default_rng(semilla)
    bs = m[rng.integers(0, len(m), (B, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
