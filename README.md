# olist_reorden_dinamico

Predicción de entregas tardías (Olist Brazilian E-Commerce) y punto de reorden (ROP) dinámico vs. clásico mediante simulación Monte Carlo.
Investigación en Data Science — 8vo. trimestre. Equipo: Catu Mux, Ochoa, García.

**Pregunta:** ¿Puede un modelo de ML estimar un ROP dinámico, a partir de la predicción de los tiempos de entrega tardía y su variabilidad, con mayor precisión que el ROP clásico?

**Modelos (los 3 más usados en la literatura revisada):** Regresión Logística/Lineal, Random Forest y XGBoost, en versión de clasificación (¿tarde?) y regresión (días).

## Notebooks
| Notebook | Contenido |
|---|---|
| `1.0-eq-carga-perfil-y-plan-eda` | Carga de los 9 datasets, calidad, integridad de llaves, objetivo preliminar y plan de EDA |
| `2.0-eq-clasificacion-tipos-de-datos` | Clasificación de las 56 columnas por tipo estadístico y rol frente a `lead_time_dias` (catálogo en `olist_rop/data_catalog.py`) y auditoría de fuga de información con prueba empírica en XGBoost |
| `3.0-eq-eda-visual-por-tipo` | EDA visual por tipo de dato contra `lead_time_dias` (21 figuras en `reports/figures/3.0_*`) y hallazgos para FE/modelado/ROP |
| `4.0-eq-feature-engineering-anti-fuga` | 52 variables sin fuga (historiales point-in-time suavizados, log, cíclicas, carga), pruebas de fuerza bruta y truncamiento, 11 figuras; salida en `data/processed/` |
| `5.0-eq-modelado-champion-provisional` | Lineal / Random Forest / XGBoost en regresión (`y_log`) y clasificación (`tarde`), purga de etiquetas, backtest; champions provisionales en `models/` |
| `6.0-eq-seleccion-productos-simulacion` | Selección de 15 categorías simulables (Syntetos–Boylan, volumen, continuidad, datos de lead time), número de réplicas y poder estadístico |
| `7.0-eq-insumos-simulacion` | Modelo de variabilidad (residuos fuera de muestra), lead time por categoría-día para cada política, pronóstico de demanda común, corte por censura (12-ago-2018) |
| `8.0-eq-simulacion-montecarlo` | 714,000 réplicas Monte Carlo (17 categorías × 3 políticas × 7 z × 2 Q × 1,000), controles de calidad y lectura preliminar; base en `data/processed/simulacion_replicas.parquet` |
| `9.0-eq-pruebas-hipotesis` | H1 a igual inventario (Wilcoxon + Holm, IC bootstrap), precisión vs servicio objetivo, costo total en 12 escenarios y sensibilidad (Q, panel, referencia) |
| `10.0-eq-protocolo-etapa2` | Protocolo preregistrado de la etapa 2: H1 = inventario necesario para 95 % de servicio, validación cruzada temporal en tres niveles, 17 categorías |
| `11.0-eq-validacion-temporal-linea-base` | Paso 1: módulo de validación cruzada temporal (`olist_rop/modeling/cv.py`) y línea base en los pliegues de 2017 |
| `12.0-eq-comparacion-modelos` | Paso 2: búsqueda Optuna (11 familias, validación cruzada I1–I3), comparación contra la regla del plazo y 3 finalistas (`models/finalistas_paso2.json`) |
| `13.0-eq-seleccion-variante-rop` | Paso 3: simulación en S1–S2 de 3 finalistas × 7 variantes del ROP + controles; política congelada en `models/politica_paso3.json` |
| `14.0-eq-evaluacion-final-2018` | Paso 4: evaluación única en B1–B4 (2018), prueba principal (modelo mixto), secundarias con Holm, costos y sensibilidades |

## Organización del proyecto (cookiecutter-data-science v2)

```
├── Makefile           <- Comandos (`make requirements`, `make lint`)
├── README.md
├── data
│   ├── external       <- Datos de terceros
│   ├── interim        <- Datos intermedios transformados
│   ├── processed      <- Tabla analítica final para modelar
│   └── raw            <- 9 CSV originales de Olist (inmutables)
├── docs
├── models             <- Modelos entrenados y predicciones
├── notebooks          <- Notebooks numerados: `número-iniciales-descripción`
├── pyproject.toml
├── references         <- Actividades 3 y 4, matriz de literatura, modelo preliminar
├── reports/figures    <- Gráficas generadas
├── requirements.txt
└── olist_rop          <- Código fuente del proyecto
    ├── config.py      <- Rutas del proyecto
    ├── dataset.py     <- Carga de los datasets de Olist
    ├── features.py    <- Feature engineering
    ├── modeling/{train,predict}.py
    └── plots.py
```

## Instalación
```
pip install -r requirements.txt   # instala también el paquete olist_rop en modo editable
```
