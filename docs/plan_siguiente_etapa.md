# Plan para la siguiente etapa (acordado el 17-nov-2026, pendiente de ejecutar)

> **Actualización 22-nov-2026:** este plan fue reemplazado por el protocolo preregistrado (`docs/protocolo_etapa2.md`).

Estado al cierre: notebooks 1.0–9.0 terminados. H1 no se rechaza en el diseño principal
(Q = 14 d, 15 categorías, p Holm = 0.16); significativa con Q = 7 d y frente a la clásica móvil.
Resumen para el equipo: `reports/Resumen_avance_ROP_dinamico.docx`.

## 1. ROP dinámico más conservador
| # | Cambio | Qué corrige |
|---|---|---|
| D1 | ROP = cuantil (p. ej. 95 %) de la demanda durante el lead time, simulada dentro de la política | La fórmula normal no capta la cola larga del lead time |
| D2 | Lead time de cuantil alto calibrado (regresión cuantílica p90 o conformal en validación) | Cobertura de la cola lenta |
| D3 | Suavizado asimétrico: sube rápido, baja lento | El ROP no cae por pocos días rápidos |
| D4 | Piso de σ_L (~70 % de la de 60 días) o mezcla ML + clásica móvil con peso ajustado en validación | σ_L predicha demasiado baja |
| D5 | Calibrar z en validación para cumplir el 95 % y evaluar en prueba | Comparación a igual objetivo de servicio |

Recomendación: D1 + D3 con z calibrado (D5).

## 2. Más poder estadístico
- Varios orígenes de entrenamiento (ventanas crecientes); unidad = categoría × periodo (~60 pares).
- Más unidades: categoría × región del vendedor (SP vs resto); relajar volumen (pet_shop).
- Métrica principal única: inventario necesario para lograr 95 % de servicio.
- Análisis de poder (efecto observado r ≈ 0.42 → ~30–40 unidades).
- Preregistrar diseño y métrica principal ANTES de correr; reportar también los resultados del 9.0.

## 3. Modelos de predicción a evaluar
| Familia | Modelos | Prioridad |
|---|---|---|
| Boosting | CatBoost, LightGBM, HistGradientBoosting | Alta |
| Distribución | NGBoost (log-normal), regresión cuantílica, Quantile Regression Forest | Alta |
| Supervivencia | XGBoost AFT (usa pedidos censurados) | Alta |
| Redes neuronales | MLP con embeddings, MLP de distribución (μ, σ), TabNet/FT-Transformer | Media |
| Ensambles | Promedio / stacking / votación | Media |
| Intervalos | Conformal (MAPIE) | Media |

- Validación: ventanas crecientes con purga (5 bloques), anidada; prueba intacta.
- Búsqueda: Optuna (60–100 configuraciones boosting, 20–30 redes; CPU sin GPU).
- Hiperparámetros de drift: peso por antigüedad y largo de la ventana de entrenamiento.
- Métricas: MAE, MedAE, sesgo, R²; pinball p50/p90/p95, cobertura, CRPS; Wilcoxon / Diebold–Mariano.
- Selección final por resultado de inventario en la simulación de validación.
- Instalar antes: lightgbm, catboost, optuna, ngboost, mapie, quantile-forest.
