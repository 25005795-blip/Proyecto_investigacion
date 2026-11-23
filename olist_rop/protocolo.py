"""Protocolo congelado de la etapa 2 (notebook 10.0, 22-nov-2026).

Fuente única de verdad para fechas, pliegues, unidades y parámetros de la evaluación final.
NO modificar después de registrar el protocolo en git: cualquier cambio posterior debe
documentarse como desviación del protocolo en el informe.
"""

# ----------------------------------------------------------------------------- periodos
CORTE_SELECCION = "2018-01-01"   # todo lo que se elige se elige con información anterior

# Pliegues internos de PREDICCIÓN (paso 2): entrenar con lo entregado antes de `inicio`,
# validar con compras en [inicio, fin) cuyo lead time ya se conocía en CORTE_SELECCION.
PLIEGUES_INTERNOS = [("I1", "2017-06-01", "2017-08-01"),
                     ("I2", "2017-08-01", "2017-10-01"),
                     ("I3", "2017-10-01", "2017-12-01")]
# Diciembre 2017 es embargo: se usa para entrenar los bloques de 2018, nunca para validar
# (19 % de sus pedidos se entregó después del corte).

# Pliegues internos de SIMULACIÓN (paso 3): elegir la variante del ROP dinámico.
PLIEGUES_SIMULACION = [("S1", "2017-08-01", "2017-10-01"),
                       ("S2", "2017-10-01", "2017-12-01")]

# Bloques EXTERNOS de evaluación (paso 4): reentrenar con lo entregado antes de `inicio`,
# sin volver a ajustar hiperparámetros ni variantes. B4 termina el 12-ago por censura.
BLOQUES_EVALUACION = [("B1", "2018-01-01", "2018-03-01"),
                      ("B2", "2018-03-01", "2018-04-15"),
                      ("B3", "2018-04-15", "2018-06-21"),
                      ("B4", "2018-06-21", "2018-08-13")]

# ----------------------------------------------------------------------------- unidades
# Elegibilidad calculada SOLO con jul–dic 2017 (notebook 10.0):
#   R1 ADI < 1.32 · R2 media >= 3 u./día · R3 < 10 % días sin venta ·
#   R4 >= 300 pedidos entregados (ene–dic 2017) · R5 categoría real
ELEGIBILIDAD = {"desde": "2017-07-01", "hasta": "2017-12-31", "adi_max": 1.32,
                "media_min": 3.0, "pct_cero_max": 10.0, "pedidos_lt_min": 300}
UNIDADES = ["auto", "baby", "bed_bath_table", "computers_accessories", "cool_stuff",
            "electronics", "fashion_bags_accessories", "furniture_decor", "garden_tools",
            "health_beauty", "housewares", "perfumery", "sports_leisure", "stationery",
            "telephony", "toys", "watches_gifts"]
UNIDAD_SENSIBILIDAD = "categoria x region del vendedor (SP / resto)"

# ----------------------------------------------------------------------------- simulación
OBJETIVO_SERVICIO = 0.95
OBJETIVOS_SECUNDARIOS = [0.90, 0.98]
Z_GRID = [0.0, 0.5, 1.0, 1.28, 1.65, 2.05, 2.33, 2.58, 3.0]
Q_PRINCIPAL, Q_SENSIBILIDAD = 14, 7
REPLICAS = 1000
CALENTAMIENTO_DIAS = 10
VENTANA_PRONOSTICO_DEMANDA = 28
VENTANA_BOOTSTRAP = 3

# ----------------------------------------------------------------------------- pruebas
ALFA = 0.05
CUANTILES_PERDIDA = [0.5, 0.9, 0.95]   # pérdida pinball para elegir modelos (paso 2)
PRESUPUESTO_OPTUNA = {"boosting": 60, "random_forest": 30, "red_neuronal": 25}
