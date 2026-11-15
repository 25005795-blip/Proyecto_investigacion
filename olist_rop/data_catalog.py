"""Catálogo de tipos de datos de Olist.

Clasifica cada columna de los 9 datasets (y las variables objetivo derivadas) por:
  - tipo_estadistico: define qué gráfica y qué tratamiento corresponde.
  - naturaleza: qué mide la variable (monetaria, temporal, geográfica, ...).
  - rol: su papel frente a la variable objetivo `lead_time_dias` (tiempo de entrega).

Uso:
    from olist_rop.data_catalog import catalogo, aplicar_tipos, columnas_por_tipo
    cat = catalogo()
    dfs = aplicar_tipos(load_olist())
"""

import pandas as pd

# --- Tipos estadísticos ------------------------------------------------------
CONTINUA = "Numérica continua"
DISCRETA = "Numérica discreta"
NOMINAL = "Categórica nominal"
ORDINAL = "Categórica ordinal"
BINARIA = "Categórica binaria"
FECHA = "Fecha-hora"
IDENTIFICADOR = "Identificador"
TEXTO = "Texto libre"

# --- Roles frente al objetivo (tiempo de entrega) ----------------------------
OBJETIVO = "Objetivo"
OBJETIVO_AUX = "Objetivo auxiliar"
PREDICTORA = "Predictora (disponible al comprar)"
FUGA = "Posterior a la compra (fuga: no usar como predictora)"
FRONTERA = "Frontera (se conoce horas después de la compra, al aprobar)"
INSUMO_OBJ = "Insumo para calcular el objetivo"
LLAVE = "Llave de unión"
DESCRIPTIVA = "Solo descriptiva"

# tabla, columna, tipo_estadistico, naturaleza, rol, nota
_CATALOGO = [
    # ---------------- objetivo y derivadas (se construyen a partir de orders)
    ("derivada", "lead_time_dias", CONTINUA, "temporal (duración)", OBJETIVO,
     "entrega al cliente − compra, en días. Variable objetivo principal"),
    ("derivada", "retraso_dias", CONTINUA, "temporal (duración)", OBJETIVO_AUX,
     "entrega al cliente − fecha estimada; > 0 = tarde"),
    ("derivada", "tarde", BINARIA, "indicador", OBJETIVO_AUX,
     "1 si retraso_dias > 0 (para la versión de clasificación)"),
    ("derivada", "plazo_prometido_dias", CONTINUA, "temporal (duración)", PREDICTORA,
     "fecha estimada − compra; se conoce al comprar"),
    # ---------------- orders
    ("orders", "order_id", IDENTIFICADOR, "llave", LLAVE, "una fila por pedido"),
    ("orders", "customer_id", IDENTIFICADOR, "llave", LLAVE, "une con customers"),
    ("orders", "order_status", NOMINAL, "estado del proceso", FUGA,
     "8 estados; es un resultado. Se usa solo para filtrar 'delivered'"),
    ("orders", "order_purchase_timestamp", FECHA, "temporal", PREDICTORA,
     "eje temporal del estudio; origen de mes, día de semana y hora"),
    ("orders", "order_approved_at", FECHA, "temporal", FRONTERA,
     "ocurre horas después de la compra (mediana 0.3 h, p90 ≈ 35 h)"),
    ("orders", "order_delivered_carrier_date", FECHA, "temporal", FUGA,
     "entrega al transportista"),
    ("orders", "order_delivered_customer_date", FECHA, "temporal", INSUMO_OBJ,
     "define lead_time_dias; nunca es predictora"),
    ("orders", "order_estimated_delivery_date", FECHA, "temporal", PREDICTORA,
     "fecha prometida al cliente al comprar"),
    # ---------------- order_items
    ("order_items", "order_id", IDENTIFICADOR, "llave", LLAVE, "varias filas por pedido"),
    ("order_items", "order_item_id", DISCRETA, "conteo (secuencia)", PREDICTORA,
     "secuencia 1..n dentro del pedido; su máximo = n.º de items"),
    ("order_items", "product_id", IDENTIFICADOR, "llave", LLAVE, "une con products"),
    ("order_items", "seller_id", IDENTIFICADOR, "llave", LLAVE,
     "une con sellers; también sirve para el historial por vendedor"),
    ("order_items", "shipping_limit_date", FECHA, "temporal", FRONTERA,
     "plazo límite de despacho; se calcula desde la aprobación (aprobación + ~6 días)"),
    ("order_items", "price", CONTINUA, "monetaria (BRL)", PREDICTORA, "asimétrica; usar escala log"),
    ("order_items", "freight_value", CONTINUA, "monetaria (BRL)", PREDICTORA,
     "flete; indicador de distancia y tamaño"),
    # ---------------- order_payments
    ("order_payments", "order_id", IDENTIFICADOR, "llave", LLAVE, "varias filas por pedido"),
    ("order_payments", "payment_sequential", DISCRETA, "conteo (secuencia)", PREDICTORA,
     "su máximo = n.º de medios de pago"),
    ("order_payments", "payment_type", NOMINAL, "medio de pago", PREDICTORA,
     "credit_card, boleto, voucher, debit_card, not_defined"),
    ("order_payments", "payment_installments", DISCRETA, "conteo", PREDICTORA, "n.º de cuotas"),
    ("order_payments", "payment_value", CONTINUA, "monetaria (BRL)", PREDICTORA, "asimétrica"),
    # ---------------- order_reviews
    ("order_reviews", "review_id", IDENTIFICADOR, "llave", DESCRIPTIVA, "tiene repetidos"),
    ("order_reviews", "order_id", IDENTIFICADOR, "llave", LLAVE, ""),
    ("order_reviews", "review_score", ORDINAL, "satisfacción (1-5)", FUGA,
     "posterior a la entrega; solo para motivar el problema"),
    ("order_reviews", "review_comment_title", TEXTO, "opinión", FUGA, "mayoría nula"),
    ("order_reviews", "review_comment_message", TEXTO, "opinión", FUGA, "mayoría nula"),
    ("order_reviews", "review_creation_date", FECHA, "temporal", FUGA, ""),
    ("order_reviews", "review_answer_timestamp", FECHA, "temporal", FUGA, ""),
    # ---------------- customers
    ("customers", "customer_id", IDENTIFICADOR, "llave", LLAVE, "uno por pedido"),
    ("customers", "customer_unique_id", IDENTIFICADOR, "llave", DESCRIPTIVA,
     "cliente real; permite ver recompra"),
    ("customers", "customer_zip_code_prefix", NOMINAL, "geográfica (código postal)", LLAVE,
     "alta cardinalidad; une con geolocation para la distancia"),
    ("customers", "customer_city", NOMINAL, "geográfica", PREDICTORA,
     "alta cardinalidad; agrupar o codificar por frecuencia"),
    ("customers", "customer_state", NOMINAL, "geográfica", PREDICTORA, "27 estados"),
    # ---------------- sellers
    ("sellers", "seller_id", IDENTIFICADOR, "llave", LLAVE, ""),
    ("sellers", "seller_zip_code_prefix", NOMINAL, "geográfica (código postal)", LLAVE,
     "une con geolocation para la distancia"),
    ("sellers", "seller_city", NOMINAL, "geográfica", PREDICTORA, "alta cardinalidad"),
    ("sellers", "seller_state", NOMINAL, "geográfica", PREDICTORA, "concentrado en SP"),
    # ---------------- products
    ("products", "product_id", IDENTIFICADOR, "llave", LLAVE, ""),
    ("products", "product_category_name", NOMINAL, "categoría de producto", PREDICTORA,
     "73 categorías; nivel de agregación del ROP"),
    ("products", "product_name_lenght", DISCRETA, "conteo (caracteres)", PREDICTORA,
     "nombre de columna con error ortográfico en origen"),
    ("products", "product_description_lenght", DISCRETA, "conteo (caracteres)", PREDICTORA, ""),
    ("products", "product_photos_qty", DISCRETA, "conteo", PREDICTORA, ""),
    ("products", "product_weight_g", CONTINUA, "medida física (g)", PREDICTORA, "asimétrica"),
    ("products", "product_length_cm", CONTINUA, "medida física (cm)", PREDICTORA,
     "registrada en enteros, pero es una medida continua"),
    ("products", "product_height_cm", CONTINUA, "medida física (cm)", PREDICTORA, "ídem"),
    ("products", "product_width_cm", CONTINUA, "medida física (cm)", PREDICTORA, "ídem"),
    # ---------------- category_translation
    ("category_translation", "product_category_name", NOMINAL, "categoría de producto", LLAVE, ""),
    ("category_translation", "product_category_name_english", NOMINAL, "categoría de producto",
     PREDICTORA, "versión en inglés de la categoría"),
    # ---------------- geolocation
    ("geolocation", "geolocation_zip_code_prefix", NOMINAL, "geográfica (código postal)", LLAVE,
     "varias filas por código postal: agregar"),
    ("geolocation", "geolocation_lat", CONTINUA, "geográfica (coordenada)", PREDICTORA,
     "insumo para distancia_km; hay puntos fuera de Brasil"),
    ("geolocation", "geolocation_lng", CONTINUA, "geográfica (coordenada)", PREDICTORA, "ídem"),
    ("geolocation", "geolocation_city", NOMINAL, "geográfica", DESCRIPTIVA, ""),
    ("geolocation", "geolocation_state", NOMINAL, "geográfica", DESCRIPTIVA, ""),
]

# Gráficas que corresponden a cada tipo (univariada y contra el objetivo lead_time_dias)
GRAFICAS_POR_TIPO = {
    CONTINUA: ("Histograma + KDE, boxplot (escala log si es asimétrica)",
               "Dispersión/hexbin vs lead_time; lead_time medio por deciles"),
    DISCRETA: ("Barras de frecuencia por valor (o histograma si hay muchos valores)",
               "Boxplot de lead_time por valor"),
    NOMINAL: ("Barras de frecuencia ordenadas (Top-N + 'otros')",
              "Boxplot/violín de lead_time por categoría; mapa si es geográfica"),
    ORDINAL: ("Barras en el orden natural de la escala",
              "Barras de lead_time medio por nivel (solo descriptivo si es fuga)"),
    BINARIA: ("Barras de proporción", "Distribución de lead_time por grupo (KDE superpuestas)"),
    FECHA: ("Serie temporal de conteos (día/semana/mes)",
            "lead_time medio y desviación por mes; heatmap día-semana × hora"),
    IDENTIFICADOR: ("No se grafica directamente", "Se agrega: n.º de pedidos por id (Pareto)"),
    TEXTO: ("No se grafica directamente", "Solo % de nulos o longitud del texto"),
}


# --- Auditoría de fuga de información (data leakage) -------------------------
# Momento de decisión del modelo: order_purchase_timestamp (el cliente acaba de comprar).
# Una variable es válida sólo si su valor ya se conoce en ese instante.
F_OBJETIVO = "Fuga del objetivo (es parte o consecuencia del tiempo de entrega)"
F_TEMPORAL = "Fuga temporal (se conoce después de la compra)"
F_FRONTERA = "Frontera (se conoce horas después, al aprobar el pago)"
F_AGREGADO = "Fuga por agregados con información futura"
F_SELECCION = "Selección condicionada al desenlace"
SEGURA = "Sin fuga (se conoce al comprar)"

# variable, origen, cuándo se conoce, tipo de fuga, por qué, veredicto
AUDITORIA_FUGA = [
    ("order_delivered_customer_date", "orders", "Al entregar (días después)", F_OBJETIVO,
     "Define el objetivo: lead_time = entrega − compra. Usarla es darle la respuesta al modelo.",
     "EXCLUIR"),
    ("order_delivered_carrier_date", "orders", "Al despachar (días después)", F_OBJETIVO,
     "lead_time = (transportista − compra) + (cliente − transportista): es un tramo del propio "
     "objetivo.", "EXCLUIR"),
    ("retraso_dias / tarde", "derivada", "Al entregar", F_OBJETIVO,
     "Se calculan con la misma fecha de entrega; son otros objetivos, no predictoras.", "EXCLUIR"),
    ("order_status", "orders", "Al final del ciclo", F_TEMPORAL,
     "Es el desenlace del pedido. En la muestra 'delivered' es constante; fuera de ella revela el "
     "resultado.", "EXCLUIR (solo para filtrar)"),
    ("review_score", "order_reviews", "Después (o cerca) de la entrega", F_TEMPORAL,
     "El cliente califica tras recibir (o no recibir) el pedido; refleja el retraso, no lo causa.",
     "EXCLUIR"),
    ("review_comment_title / message", "order_reviews", "Después de la entrega", F_TEMPORAL,
     "Texto escrito por el cliente sobre la entrega ya ocurrida.", "EXCLUIR"),
    ("review_creation_date / answer_timestamp", "order_reviews", "Después de la entrega",
     F_TEMPORAL, "Olist envía la encuesta al entregar o al vencer la fecha estimada: su fecha "
     "delata el retraso.", "EXCLUIR"),
    ("order_approved_at", "orders", "Horas después de la compra", F_FRONTERA,
     "No se conoce en el instante de compra. Si el pago tarda (boleto), anticipa demora.",
     "EXCLUIR del modelo principal; solo análisis de sensibilidad"),
    ("shipping_limit_date", "order_items", "Al aprobar el pago", F_FRONTERA,
     "Se calcula como aprobación + plazo del vendedor; arrastra la información de la aprobación.",
     "EXCLUIR del modelo principal; solo análisis de sensibilidad"),
    ("Historial del vendedor / categoría (media, desviación, % tarde)", "derivada",
     "Depende de cómo se calcule", F_AGREGADO,
     "Si se calcula con todo el dataset incluye el lead time del propio pedido y de pedidos "
     "futuros.", "USAR solo point-in-time: pedidos ENTREGADOS antes de la compra"),
    ("N.º de compras del cliente (customer_unique_id)", "derivada", "Depende de cómo se calcule",
     F_AGREGADO, "Contar sobre todo el periodo usa compras futuras del cliente.",
     "USAR solo con compras anteriores"),
    ("Filtrar solo pedidos 'delivered'", "orders", "Al final del ciclo", F_SELECCION,
     "Al comprar no se sabe si el pedido será entregado; los cancelados quedan fuera.",
     "Declarar como limitación (Actividad 4)"),
    ("order_purchase_timestamp", "orders", "Al comprar", SEGURA,
     "Es el momento de decisión: mes, día, hora.", "USAR"),
    ("order_estimated_delivery_date", "orders", "Al comprar", SEGURA,
     "Olist la informa en el checkout (solo fecha, sin hora). Supuesto: no se actualiza.",
     "USAR (como plazo prometido en días)"),
    ("price, freight_value, n.º de items", "order_items", "Al comprar", SEGURA,
     "Forman parte del carrito.", "USAR"),
    ("payment_type, payment_installments, payment_value", "order_payments", "Al comprar", SEGURA,
     "Se eligen en el checkout.", "USAR"),
    ("Atributos del producto y categoría", "products", "Al comprar", SEGURA,
     "Atributos estáticos del catálogo (supuesto: no cambian en el periodo).", "USAR"),
    ("Estado/ciudad/CP de cliente y vendedor; distancia", "customers, sellers, geolocation",
     "Al comprar", SEGURA, "Direcciones conocidas al comprar.", "USAR"),
]


def auditoria_fuga() -> pd.DataFrame:
    """Tabla de auditoría de disponibilidad temporal de las variables."""
    return pd.DataFrame(AUDITORIA_FUGA, columns=["variable", "origen", "cuando_se_conoce",
                                                 "tipo_de_fuga", "por_que", "veredicto"])


# Columnas crudas que nunca deben entrar como predictoras del modelo principal.
COLUMNAS_EXCLUIDAS = [
    "order_delivered_customer_date", "order_delivered_carrier_date", "order_status",
    "order_approved_at", "shipping_limit_date", "review_id", "review_score",
    "review_comment_title", "review_comment_message", "review_creation_date",
    "review_answer_timestamp", "retraso_dias", "tarde",
]


def historial_point_in_time(df: pd.DataFrame, clave: str, valor: str = "lead_time_dias",
                            t_decision: str = "order_purchase_timestamp",
                            t_conocido: str = "order_delivered_customer_date",
                            prefijo: str | None = None, etiqueta: str = "lt") -> pd.DataFrame:
    """Estadísticos históricos de `valor` por `clave` sin fuga.

    Para cada pedido usa solo los pedidos de la misma clave cuyo valor ya se conocía
    (entregados ANTES de la compra actual). Devuelve n, media y desviación, alineados al índice.
    """
    prefijo = prefijo or clave
    ev = (df[[clave, t_conocido, valor]].dropna().sort_values(t_conocido)
          .rename(columns={t_conocido: "_t"}))
    g = ev.groupby(clave)[valor]
    ev["_n"] = g.cumcount() + 1
    ev["_s"] = g.cumsum()
    ev["_s2"] = (ev[valor] ** 2).groupby(ev[clave]).cumsum()
    q = df[[clave, t_decision]].reset_index().rename(columns={t_decision: "_t"}).sort_values("_t")
    m = pd.merge_asof(q, ev[[clave, "_t", "_n", "_s", "_s2"]], on="_t", by=clave,
                      allow_exact_matches=False, direction="backward").set_index("index")
    m = m.reindex(df.index)
    n = m["_n"].fillna(0)
    media = m["_s"] / n.where(n > 0)
    var = (m["_s2"] / n.where(n > 0) - media ** 2).clip(lower=0) * n / (n - 1).where(n > 1)
    return pd.DataFrame({f"{prefijo}_n_prev": n, f"{prefijo}_{etiqueta}_media_prev": media,
                         f"{prefijo}_{etiqueta}_sd_prev": var ** 0.5}, index=df.index)


def catalogo() -> pd.DataFrame:
    """Devuelve el catálogo de columnas con su tipo, rol y gráficas recomendadas."""
    df = pd.DataFrame(
        _CATALOGO, columns=["tabla", "columna", "tipo_estadistico", "naturaleza", "rol", "nota"]
    )
    df["grafica_univariada"] = df.tipo_estadistico.map(lambda t: GRAFICAS_POR_TIPO[t][0])
    df["grafica_vs_objetivo"] = df.tipo_estadistico.map(lambda t: GRAFICAS_POR_TIPO[t][1])
    return df


def columnas_por_tipo(tipo: str, tabla: str | None = None, excluir_fuga: bool = False) -> list:
    """Lista de columnas de un tipo estadístico (opcionalmente de una tabla y sin fuga)."""
    c = catalogo()
    c = c[c.tipo_estadistico == tipo]
    if tabla:
        c = c[c.tabla == tabla]
    if excluir_fuga:
        c = c[c.rol != FUGA]
    return c.columna.tolist()


# tipo estadístico -> dtype de pandas recomendado
_DTYPE = {
    CONTINUA: "float64",
    DISCRETA: "Int64",
    NOMINAL: "category",
    BINARIA: "Int8",
    ORDINAL: "ordinal",
    FECHA: "datetime64[ns]",
    IDENTIFICADOR: "string",
    TEXTO: "string",
}


def aplicar_tipos(dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convierte cada columna al dtype de pandas que corresponde a su tipo estadístico."""
    c = catalogo()
    out = {}
    for name, df in dfs.items():
        df = df.copy()
        for _, r in c[c.tabla == name].iterrows():
            col, tipo = r.columna, r.tipo_estadistico
            if col not in df:
                continue
            if tipo == ORDINAL:
                df[col] = pd.Categorical(df[col], categories=sorted(df[col].dropna().unique()),
                                         ordered=True)
            elif tipo == FECHA:
                df[col] = pd.to_datetime(df[col])
            else:
                df[col] = df[col].astype(_DTYPE[tipo])
        out[name] = df
    return out
