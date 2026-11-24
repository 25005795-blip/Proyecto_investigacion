# Protocolo preregistrado — Etapa 2 (22-nov-2026)

Documento completo: `notebooks/10.0-eq-protocolo-etapa2.ipynb`.
Constantes congeladas: `olist_rop/protocolo.py`.

## Resumen
- **H1:** para alcanzar 95 % de servicio por ciclo, el ROP dinámico requiere menos inventario promedio que el clásico.
- **Métrica principal:** reducción (%) de Inv95 = (Inv95 clásica − Inv95 dinámica) / Inv95 clásica, por categoría y bloque.
- **Prueba principal:** modelo mixto Reducción ~ 1 + (1 | categoría), unilateral, α = 0.05.
  Robustez: Wilcoxon sobre promedios por categoría (n = 17), bootstrap de categorías, efecto fijo de bloque.
- **Unidades:** 17 categorías elegibles con datos de jul–dic 2017 (sensibilidad: categoría × región del vendedor).
- **Validación cruzada temporal:** pliegues internos de predicción I1–I3 y de simulación S1–S2 en 2017
  (embargo en diciembre de 2017); bloques de evaluación B1–B4 en 2018, con reentrenamiento y sin reajuste.
- **Diseño principal:** Q = 14 días (Q = 7 como sensibilidad), z ∈ {0 … 3.0}, 1,000 réplicas, números aleatorios comunes.
- **Secundarias (Holm):** cumplimiento operativo con z calibrado, reducción al 90 % y 98 %, quiebres y fill rate,
  costo, control de fórmula (clásica con la misma fórmula) y clásica móvil.
- Los notebooks 5.0–9.0 se reportan como análisis exploratorio.

Cualquier cambio posterior a este commit se documenta como desviación del protocolo.

## Registro de agregados y desviaciones

| Fecha | Tipo | Cambio | Motivo | ¿Antes de evaluar 2018? |
|---|---|---|---|---|
| 22-nov-2026 | Agregado al paso 2 | Candidatos con objetivo relativo a la promesa: log(lead time) − log(plazo prometido) | En los pliegues de 2017, la regla "plazo × razón" supera a los modelos de ML con configuración fija (notebook 11.0); los modelos se anclan al nivel del periodo anterior | Sí (solo se usaron pliegues de 2017) |
| 22-nov-2026 | Agregado a pasos 2 y 3 | La regla "plazo × razón" se agrega como línea base a superar en el paso 2 y como política de referencia en el paso 3 | Es la mejor línea base de 2017 | Sí |
| 22-nov-2026 | Desviación (cómputo) | NGBoost: 12 configuraciones en lugar de 60 | ~1.5 min por configuración con 50 árboles en la prueba de humo; 60 configuraciones serían > 10 h | Sí |
| 22-nov-2026 | Desviación (cómputo) | Tope de tiempo por familia (15–90 min, ver `busqueda.py`); las familias lentas (CatBoost, NGBoost, redes) pueden completar menos configuraciones que el presupuesto. Se reporta el número real | Acotar el cómputo total en CPU sin GPU | Sí |
| 22-nov-2026 | Agregado al paso 2 | Hiperparámetros comunes a todas las familias: objetivo (abs/rel), peso por antigüedad (vida media 30–240 d) y ventana (180/365 d) | Previstos en el protocolo; se concretan los valores | Sí |
| 23-nov-2026 | Concreción del paso 3 | D1 = cuantil Φ(z) de la demanda durante el lead time con L log-normal (momentos de la mezcla) y demanda Normal(d̂·L, σ_d·√L) truncada en 0, 4,000 sorteos fijos; D3 = suavizado de L_t y σ_L,t con α 0.5 al subir y 0.1 al bajar; D4 = σ_L,t ≥ 0.7 × desviación de 60 días | El protocolo nombraba las variantes sin fijar sus parámetros | Sí (fijado antes de correr 13.0) |
| 23-nov-2026 | Concreción del paso 3 | Criterio "menor Inv₉₅ promedio" aplicado en forma relativa (Reducción₉₅ promedio vs clásica); empate = diferencia < 1 punto porcentual → gana la variante más simple | Evitar que las categorías de mayor volumen dominen el promedio | Sí |
| 23-nov-2026 | Hallazgo del paso 3 | En S1–S2 ninguna combinación finalista × variante necesita menos inventario que la clásica (mejor: XGBoost AFT + D3+D4, −1.1 %; elegida por simplicidad XGBoost AFT + D0, −1.9 %). 5 categoría-pliegue de S2 se excluyen porque la clásica no llega al 95 % | Se reporta tal cual; la selección sigue la regla preregistrada | Sí |
| 23-nov-2026 | Concreción del paso 4 | S1: z calibrado = el que logra 95 % en el periodo anterior (B1 usa S2; si no llega, z = 3.0); prueba = |servicio − 95 %| menor para la dinámica (Wilcoxon sobre categorías). S5 coincide con la prueba principal porque la variante elegida es D0. S4 descriptiva (12 escenarios del 9.0, precio medio 2017). Familia de Holm: S1, S2 (90/98 %), S3 (quiebres, fill rate), S6 | El protocolo no fijaba la prueba de S1 ni la familia exacta | Sí (registrado antes de correr 14.0) |
