"""Construcción de la tabla analítica a nivel pedido.

`tabla_pedidos(dfs)` une los 9 datasets en una fila por pedido entregado, con el objetivo
`lead_time_dias`, variables conocidas al comprar y algunas columnas solo descriptivas
(marcadas con prefijo `desc_`, p. ej. la reseña) que NUNCA deben entrar al modelo.
Las variables históricas point-in-time se agregan en el notebook de feature engineering.
"""

import numpy as np
import pandas as pd

# Límites aproximados de Brasil para descartar coordenadas erróneas de geolocation
_LAT, _LNG = (-34.0, 5.5), (-74.0, -34.0)


def _dias(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a - b).dt.total_seconds() / 86400


def centroides_cp(geo: pd.DataFrame) -> pd.DataFrame:
    """Mediana de lat/lng por prefijo de código postal, solo con puntos dentro de Brasil."""
    g = geo[geo.geolocation_lat.between(*_LAT) & geo.geolocation_lng.between(*_LNG)]
    return g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()


def haversine_km(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def tabla_pedidos(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    o, it, pay = dfs["orders"], dfs["order_items"], dfs["order_payments"]
    prod, tr = dfs["products"], dfs["category_translation"]
    cus, sel, rev = dfs["customers"], dfs["sellers"], dfs["order_reviews"]

    d = o[o.order_status == "delivered"].dropna(
        subset=["order_delivered_customer_date", "order_estimated_delivery_date"]).copy()
    d["lead_time_dias"] = _dias(d.order_delivered_customer_date, d.order_purchase_timestamp)
    d["retraso_dias"] = _dias(d.order_delivered_customer_date, d.order_estimated_delivery_date)
    d["tarde"] = (d.retraso_dias > 0).astype(int)
    d["plazo_prometido_dias"] = _dias(d.order_estimated_delivery_date, d.order_purchase_timestamp)

    # items -> pedido (vendedor y producto principal = primer item)
    ia = it.groupby("order_id").agg(n_items=("order_item_id", "max"), precio=("price", "sum"),
                                    flete=("freight_value", "sum"),
                                    n_vendedores=("seller_id", "nunique"))
    first = it.sort_values("order_item_id").drop_duplicates("order_id").set_index("order_id")
    d = d.join(ia, on="order_id")
    d["seller_id"] = d.order_id.map(first.seller_id)
    d["product_id"] = d.order_id.map(first.product_id)
    d["ratio_flete"] = d.flete / d.precio

    # producto
    p = prod.merge(tr, on="product_category_name", how="left")
    p["categoria"] = p.product_category_name_english.fillna(p.product_category_name).fillna(
        "sin_categoria")
    p["volumen_cm3"] = p.product_length_cm * p.product_height_cm * p.product_width_cm
    p = p.rename(columns={"product_weight_g": "peso_g", "product_photos_qty": "n_fotos",
                          "product_name_lenght": "largo_nombre",
                          "product_description_lenght": "largo_descripcion"})
    d = d.merge(p[["product_id", "categoria", "peso_g", "volumen_cm3", "n_fotos",
                   "largo_nombre", "largo_descripcion"]], on="product_id", how="left")

    # pagos
    pg = pay.groupby("order_id").agg(cuotas=("payment_installments", "max"),
                                     n_pagos=("payment_sequential", "max"),
                                     valor_pago=("payment_value", "sum"))
    tipo = pay.sort_values("payment_sequential").drop_duplicates("order_id").set_index(
        "order_id").payment_type
    d = d.join(pg, on="order_id")
    d["tipo_pago"] = d.order_id.map(tipo)

    # geografía
    d = d.merge(cus[["customer_id", "customer_unique_id", "customer_zip_code_prefix",
                     "customer_city", "customer_state"]], on="customer_id", how="left")
    d = d.merge(sel[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]],
                on="seller_id", how="left")
    gz = centroides_cp(dfs["geolocation"])
    for quien in ("customer", "seller"):
        z = d[f"{quien}_zip_code_prefix"]
        d[f"{quien}_lat"] = z.map(gz.geolocation_lat)
        d[f"{quien}_lng"] = z.map(gz.geolocation_lng)
    d["distancia_km"] = haversine_km(d.seller_lat, d.seller_lng, d.customer_lat, d.customer_lng)
    d["mismo_estado"] = (d.customer_state == d.seller_state).astype(int)

    # calendario (momento de la compra)
    t = d.order_purchase_timestamp
    d["anio_mes"] = t.dt.to_period("M").dt.to_timestamp()
    d["mes"], d["dia_semana"], d["hora"] = t.dt.month, t.dt.dayofweek, t.dt.hour

    # SOLO DESCRIPTIVA (fuga): reseña
    d["desc_review_score"] = d.order_id.map(rev.groupby("order_id").review_score.mean())

    # partición cronológica 70/15/15
    d = d.sort_values("order_purchase_timestamp").reset_index(drop=True)
    n = len(d)
    c1, c2 = t.sort_values().iloc[int(.70 * n)], t.sort_values().iloc[int(.85 * n)]
    d["particion"] = np.select([d.order_purchase_timestamp < c1,
                                d.order_purchase_timestamp < c2], ["train", "valid"], "test")
    return d


# =============================================================================
# FEATURE ENGINEERING SIN FUGA (notebook 4.0)
# Reglas:
#   T1  todo se calcula respecto al instante de compra (order_purchase_timestamp).
#   T4  agregados históricos = solo pedidos ENTREGADOS antes de la compra.
#   T5  todo lo que "aprende" de los datos (agrupar categorías raras, elegir variables)
#       se ajusta SOLO con la partición train.
#   Los conteos de volumen usan TODOS los pedidos comprados (también los que después se
#   cancelan): filtrar por 'delivered' revelaría el desenlace futuro.
# =============================================================================
from olist_rop.data_catalog import COLUMNAS_EXCLUIDAS, historial_point_in_time  # noqa: E402

REGION = {**dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "Norte"),
          **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Nordeste"),
          **dict.fromkeys(["DF", "GO", "MT", "MS"], "Centro-Oeste"),
          **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Sudeste"),
          **dict.fromkeys(["PR", "RS", "SC"], "Sur")}

T_COMPRA, T_ENTREGA = "order_purchase_timestamp", "order_delivered_customer_date"


def _ciclico(x, periodo):
    ang = 2 * np.pi * x / periodo
    return np.sin(ang), np.cos(ang)


def ventana_movil_pit(df: pd.DataFrame, valor: str, dias: int,
                      t_decision: str = T_COMPRA, t_conocido: str = T_ENTREGA):
    """n, media y desviación de `valor` de los pedidos ENTREGADOS en los `dias` previos
    a cada compra (ventana [t - dias, t), sin incluir el instante t)."""
    ev = df[[t_conocido, valor]].dropna().sort_values(t_conocido)
    te = ev[t_conocido].values
    v = ev[valor].values.astype(float)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cs2 = np.concatenate([[0.0], np.cumsum(v ** 2)])
    tq = df[t_decision].values
    hi = np.searchsorted(te, tq, side="left")
    lo = np.searchsorted(te, tq - np.timedelta64(dias, "D"), side="left")
    n = (hi - lo).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        media = (cs[hi] - cs[lo]) / n
        var = ((cs2[hi] - cs2[lo]) / n - media ** 2).clip(min=0) * n / (n - 1)
    return n, np.where(n > 0, media, np.nan), np.where(n > 1, np.sqrt(var), np.nan)


def conteo_previo(tiempos_eventos: pd.Series, tiempos_consulta: pd.Series, dias: int):
    """Cuántos eventos ocurrieron en [t - dias, t) para cada t de consulta."""
    te = np.sort(tiempos_eventos.dropna().values)
    tq = tiempos_consulta.values
    return (np.searchsorted(te, tq, side="left")
            - np.searchsorted(te, tq - np.timedelta64(dias, "D"), side="left"))


def historial_suavizado(df: pd.DataFrame, clave: str, prefijo: str, k: float = 10,
                        valor: str = "lead_time_dias", etiqueta: str = "lt") -> pd.DataFrame:
    """Historial point-in-time por `clave` con suavizado bayesiano hacia el promedio
    global (también point-in-time): media_suav = (n·media + k·prior) / (n + k)."""
    h = historial_point_in_time(df, clave, valor=valor, prefijo=prefijo, etiqueta=etiqueta)
    g = historial_point_in_time(df.assign(_todos=1), "_todos", valor=valor, prefijo="_g",
                                etiqueta=etiqueta)
    n = h[f"{prefijo}_n_prev"]
    m, s = h[f"{prefijo}_{etiqueta}_media_prev"], h[f"{prefijo}_{etiqueta}_sd_prev"]
    pm, ps = g[f"_g_{etiqueta}_media_prev"], g[f"_g_{etiqueta}_sd_prev"]
    out = pd.DataFrame(index=df.index)
    out[f"{prefijo}_n_prev"] = n
    out[f"{prefijo}_{etiqueta}_media_cruda"] = m
    out[f"{prefijo}_{etiqueta}_media_suav"] = (n * m.fillna(0) + k * pm) / (n + k)
    n1 = (n - 1).clip(lower=0)
    out[f"{prefijo}_{etiqueta}_sd_suav"] = np.sqrt((n1 * s.fillna(0) ** 2 + k * ps ** 2) / (n1 + k))
    return out


GRUPOS_FEATURES = {
    "calendario": ["mes_sin", "mes_cos", "dow_sin", "dow_cos", "hora_sin", "hora_cos",
                   "fin_de_semana", "dia_mes", "semana_black_friday", "dias_a_navidad"],
    "plazo": ["plazo_prometido_dias", "plazo_log"],
    "carrito_producto_pago": ["n_items", "n_vendedores", "multi_vendedor", "precio_log",
                              "flete_log", "ratio_flete_log", "peso_log", "volumen_log",
                              "densidad_log", "n_fotos", "cuotas", "n_pagos"],
    "geografia": ["distancia_log", "distancia_faltante", "mismo_estado", "customer_lat",
                  "customer_lng", "seller_lat", "seller_lng"],
    "historial_pit": ["vend_n_prev", "vend_lt_media_suav", "vend_lt_sd_suav",
                      "vend_tarde_media_suav", "cat_lt_media_suav", "cat_lt_sd_suav",
                      "ruta_n_prev", "ruta_lt_media_suav", "ruta_lt_sd_suav",
                      "estcli_lt_media_suav", "estcli_lt_sd_suav"],
    "carga": ["carga_7d", "carga_vendedor_30d", "cliente_compras_prev"],
    "categoricas": ["categoria_agr", "tipo_pago", "customer_state", "seller_state",
                    "region_cliente", "region_vendedor", "ruta_region"],
}
# Sin fuga, pero descartadas en validación: la ventana se indexa por fecha de ENTREGA, así que
# llega con desfase (tras feb–mar 2018 refleja pedidos lentos ya superados) y empeora el modelo.
DESCARTADAS_VALIDACION = ["global_lt_media_14d", "global_lt_sd_14d", "global_lt_media_30d",
                          "global_lt_sd_30d"]


def construir_features(d: pd.DataFrame, orders: pd.DataFrame, customers: pd.DataFrame,
                       items: pd.DataFrame, k: float = 10,
                       min_categoria: int = 100) -> pd.DataFrame:
    """Agrega las variables de ingeniería a la tabla de pedidos (salida de tabla_pedidos).

    `orders`, `customers` e `items` son las tablas crudas completas (todos los estados),
    usadas solo para conteos de volumen y recompra, que se conocen al comprar.
    """
    f = d.copy()
    train = f.particion == "train"

    # ---- objetivo transformado
    f["y_log"] = np.log(f.lead_time_dias)

    # ---- calendario (codificación cíclica) y eventos conocidos al comprar
    t = f[T_COMPRA]
    f["mes_sin"], f["mes_cos"] = _ciclico(t.dt.month - 1, 12)
    f["dow_sin"], f["dow_cos"] = _ciclico(t.dt.dayofweek, 7)
    f["hora_sin"], f["hora_cos"] = _ciclico(t.dt.hour + t.dt.minute / 60, 24)
    f["fin_de_semana"] = (t.dt.dayofweek >= 5).astype(int)
    f["dia_mes"] = t.dt.day
    f["semana_black_friday"] = t.between("2017-11-20", "2017-11-28").astype(int)
    navidad = pd.to_datetime(t.dt.year.astype(str) + "-12-25")
    f["dias_a_navidad"] = (navidad - t.dt.normalize()).dt.days
    f.loc[f.dias_a_navidad < 0, "dias_a_navidad"] += 365
    f["plazo_log"] = np.log1p(f.plazo_prometido_dias)

    # ---- carrito, producto, pago (log por asimetría)
    f["precio_log"], f["flete_log"] = np.log1p(f.precio), np.log1p(f.flete)
    f["ratio_flete_log"] = np.log1p(f.ratio_flete)
    f["multi_vendedor"] = (f.n_vendedores > 1).astype(int)
    f["peso_log"] = np.log1p(f.peso_g)
    f["volumen_log"] = np.log1p(f.volumen_cm3)
    f["densidad_log"] = np.log1p(f.peso_g / f.volumen_cm3.replace(0, np.nan))
    # categorías raras: frecuencia calculada SOLO en train (T5)
    frec = f.loc[train, "categoria"].value_counts()
    comunes = frec[frec >= min_categoria].index
    f["categoria_agr"] = f.categoria.where(f.categoria.isin(comunes), "otras")

    # ---- geografía
    f["distancia_log"] = np.log1p(f.distancia_km)
    f["distancia_faltante"] = f.distancia_km.isna().astype(int)
    f["region_cliente"] = f.customer_state.map(REGION)
    f["region_vendedor"] = f.seller_state.map(REGION)
    f["ruta_region"] = f.region_vendedor + " → " + f.region_cliente
    f["ruta_estado"] = f.seller_state + " → " + f.customer_state

    # ---- historiales point-in-time con suavizado (T4)
    f = f.join(historial_suavizado(f, "seller_id", "vend", k))
    f = f.join(historial_suavizado(f, "seller_id", "vend", k, valor="tarde", etiqueta="tarde")
               [["vend_tarde_media_suav"]])
    f = f.join(historial_suavizado(f, "categoria", "cat", k).drop(columns="cat_n_prev"))
    f = f.join(historial_suavizado(f, "ruta_estado", "ruta", k))
    f = f.join(historial_suavizado(f, "customer_state", "estcli", k).drop(columns="estcli_n_prev"))

    # ---- ventanas móviles globales (capturan el drift reciente del lead time)
    for dias in (14, 30):
        _, m, s = ventana_movil_pit(f, "lead_time_dias", dias)
        f[f"global_lt_media_{dias}d"], f[f"global_lt_sd_{dias}d"] = m, s

    # ---- carga: TODOS los pedidos comprados en los días previos (cualquier estado)
    f["carga_7d"] = conteo_previo(orders[T_COMPRA], f[T_COMPRA], 7)
    ev = (items[["order_id", "seller_id"]].drop_duplicates()
          .merge(orders[["order_id", T_COMPRA]], on="order_id"))
    ev_por_vendedor = dict(tuple(ev.groupby("seller_id")[T_COMPRA]))
    f["carga_vendedor_30d"] = 0
    for sid, g in f.groupby("seller_id")[T_COMPRA]:
        f.loc[g.index, "carga_vendedor_30d"] = conteo_previo(ev_por_vendedor[sid], g, 30)

    # ---- recompra del cliente: compras previas en cualquier estado
    oc = orders[["customer_id", T_COMPRA]].merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id").sort_values(T_COMPRA)
    # rank 'min': compras estrictamente anteriores; compras simultáneas no se cuentan entre sí
    oc["cliente_compras_prev"] = (oc.groupby("customer_unique_id")[T_COMPRA]
                                  .rank(method="min").astype(int) - 1)
    f["cliente_compras_prev"] = f.customer_id.map(oc.set_index("customer_id").cliente_compras_prev)

    todas = [c for g in GRUPOS_FEATURES.values() for c in g] + DESCARTADAS_VALIDACION
    prohibidas = set(todas) & (set(COLUMNAS_EXCLUIDAS) | {"lead_time_dias", "y_log"})
    assert not prohibidas, f"Variables con fuga en el set de features: {prohibidas}"
    return f
