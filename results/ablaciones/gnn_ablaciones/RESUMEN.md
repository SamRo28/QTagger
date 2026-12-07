# Ablaciones de la GNN: gnn_ablaciones (fase 13)

Análisis exploratorio. **Sin test.** Generado con `qcclass informe-ablaciones-gnn` (solo lectura de MLflow). Regla fijada el 30-11-2026, antes de ver resultados (`PLAN_Modelos.md`, fase 13).

## Validación cruzada (`aleatorio`, 5 bloques)

σ (completo, 3 semillas por bloque, combinada sobre los bloques, 10 g. l.) = 0.36 puntos de F1 macro de algoritmo. Δ = media sobre los bloques de (ablación − media de las semillas del completo); SD(Δ) = σ·√((1/n_ablación + 1/n_completo)/5). |Δ| < 2·SD: indistinguible del ruido de entrenamiento; |Δ| ≥ 3·SD: efecto; entre medias: dudosa (se añaden semillas y se reporta lo que salga). Bootstrap pareado por grupos (incertidumbre de los datos): semilla 42 de la ablación frente al intento de referencia, predicciones fuera de bloque de los 5 bloques juntas.

| Ablación | Semillas | F1 alg. (%) | Δ alg. (puntos) | SD(Δ) | \|Δ\|/SD | Lectura | Bootstrap alg. [IC 95 %] | Δ fam. (puntos) | Bootstrap fam. [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| sin_angulos | 1 | 93.82 | -3.76 | 0.18 | 20.39 | efecto | -4.04 [-4.72, -3.41] | +0.16 | +0.01 [-0.37, +0.41] |
| solo_adelante | 3 | 97.21 | -0.37 | 0.13 | 2.86 | dudosa | -0.79 [-1.26, -0.37] | -0.24 | -0.37 [-0.83, +0.13] |
| sin_direccion | 1 | 97.57 | -0.02 | 0.18 | 0.09 | indistinguible del ruido de entrenamiento | -0.33 [-0.73, +0.03] | -0.10 | -0.25 [-0.74, +0.28] |
| sin_rol | 1 | 97.40 | -0.19 | 0.18 | 1.00 | indistinguible del ruido de entrenamiento | -0.50 [-0.90, -0.12] | -0.02 | -0.17 [-0.60, +0.25] |
| grafo_cubits | 1 | 88.59 | -8.99 | 0.18 | 48.74 | efecto | -9.30 [-10.17, -8.54] | -1.82 | -1.96 [-2.76, -1.25] |
| sin_familia | 1 | 97.67 | +0.09 | 0.18 | 0.49 | indistinguible del ruido de entrenamiento | -0.23 [-0.59, +0.11] | — | — |
| sin_jk | 1 | 97.80 | +0.22 | 0.18 | 1.21 | indistinguible del ruido de entrenamiento | -0.09 [-0.45, +0.28] | +0.23 | +0.06 [-0.36, +0.54] |

## `por_tamano` (train → val, 5 semillas)

σ_pt (combinada de las semillas de los 8 modelos terminados, 32 g. l.) = 0.29 puntos; SD(Δ) = σ_pt·√(1/n + 1/n); mismos umbrales, sin ronda extra. ⚠ = desviación de las semillas mayor que 2·σ_pt. Bootstrap pareado: semilla 42 de la ablación frente a la del completo.

| Modelo | Semillas | F1 alg. (%) | Desviación | Δ alg. (puntos) | SD(Δ) | \|Δ\|/SD | Lectura | Bootstrap alg. [IC 95 %] | F1 fam. (%) | Bootstrap fam. [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|---|
| completo | 5 | 98.97 | 0.20 | — | — | — | — | — | 99.69 | — |
| sin_angulos | 5 | 95.82 | 0.35 | -3.15 | 0.18 | 17.12 | efecto | -3.13 [-4.58, -1.95] | 99.50 | -0.12 [-0.75, +0.94] |
| solo_adelante | 5 | 98.53 | 0.23 | -0.44 | 0.18 | 2.39 | dudosa | -0.30 [-1.42, +0.52] | 98.97 | -0.62 [-1.62, +0.16] |
| sin_direccion | 5 | 99.16 | 0.11 | +0.19 | 0.18 | 1.02 | indistinguible del ruido de entrenamiento | -0.10 [-0.46, +0.16] | 99.50 | -0.56 [-1.68, -0.06] |
| sin_rol | 5 | 98.58 | 0.20 | -0.40 | 0.18 | 2.16 | dudosa | -0.69 [-1.76, +0.09] | 99.25 | -0.53 [-1.47, +0.29] |
| grafo_cubits | 5 | 90.74 | 0.49 | -8.24 | 0.18 | 44.74 | efecto | -8.23 [-9.78, -7.38] | 98.98 | -0.53 [-1.32, +0.52] |
| sin_familia | 5 | 98.91 | 0.31 | -0.07 | 0.18 | 0.36 | indistinguible del ruido de entrenamiento | +0.02 [-0.63, +0.68] | — | — |
| sin_jk | 5 | 99.03 | 0.28 | +0.06 | 0.18 | 0.31 | indistinguible del ruido de entrenamiento | -0.05 [-0.62, +0.56] | 99.71 | +0.31 [-0.03, +1.36] |

Las semillas se comparten entre modelos (empareja las comparaciones); SD(Δ) las trata como independientes, así que es conservadora. `sin_familia` (λ = 0) no entrena la cabeza de familia: su F1 de familia no se interpreta (—). El completo no tiene lectura: es la referencia de las demás filas.

## Sensibilidad: validación cruzada sin la semilla 42 del completo

La semilla 42 del completo es el intento de referencia de la búsqueda: se eligió por ser el mejor de todos **en estos mismos bloques**, así que su F1 lleva a favor parte de la suerte que lo hizo ganar (maldición del ganador) y aleja al completo de las ablaciones. Aquí el completo son solo sus semillas nuevas (43 y 44), entrenadas para esta fase. Es un análisis exploratorio: la lectura oficial es la de la tabla anterior, con la regla fijada antes de ver resultados. `por_tamano` no se repite: allí todas las semillas del completo son entrenamientos nuevos.

### Cuánto se separa el intento de referencia de las semillas 43 y 44

| Bloque | Semilla 42 (referencia) (%) | Media de 43 y 44 (%) | Diferencia (puntos) |
|---|---|---|---|
| 0 | 97.52 | 96.97 | +0.56 |
| 1 | 97.97 | 96.93 | +1.03 |
| 2 | 96.96 | 96.53 | +0.43 |
| 3 | 98.50 | 98.23 | +0.27 |
| 4 | 98.59 | 98.44 | +0.15 |
| media | 97.91 | 97.42 | +0.49 |

### Regla sin la referencia

σ (completo, semillas 43 y 44, combinada sobre los bloques, 5 g. l.) = 0.19 puntos. Δ = media sobre los bloques de (ablación − media de las semillas 43 y 44 del completo); SD(Δ) = σ·√((1/n_ablación + 1/2)/5); mismos umbrales. Bootstrap pareado por grupos del algoritmo: semilla 42 de la ablación frente a cada semilla nueva del completo, predicciones fuera de bloque de los 5 bloques juntas.

| Ablación | Δ oficial (puntos) | Lectura oficial | Δ sin referencia (puntos) | SD(Δ) | \|Δ\|/SD | Lectura sin referencia | Bootstrap frente a 43 [IC 95 %] | Bootstrap frente a 44 [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| sin_angulos | -3.76 | efecto | -3.60 | 0.10 | 35.30 | efecto | -3.49 [-4.16, -2.83] | -3.64 [-4.34, -2.98] |
| solo_adelante | -0.37 | dudosa | -0.21 | 0.08 | 2.77 | dudosa | -0.24 [-0.63, +0.15] | -0.39 [-0.83, +0.04] |
| sin_direccion | -0.02 | indistinguible del ruido de entrenamiento | +0.15 | 0.10 | 1.44 | indistinguible del ruido de entrenamiento | +0.22 [-0.11, +0.56] | +0.08 [-0.32, +0.46] |
| sin_rol | -0.19 | indistinguible del ruido de entrenamiento | -0.02 | 0.10 | 0.22 | indistinguible del ruido de entrenamiento | +0.06 [-0.26, +0.39] | -0.09 [-0.50, +0.31] |
| grafo_cubits | -8.99 | efecto | -8.83 | 0.10 | 86.62 | efecto | -8.75 [-9.58, -7.99] | -8.89 [-9.77, -8.11] |
| sin_familia | +0.09 | indistinguible del ruido de entrenamiento | +0.25 | 0.10 | 2.48 | dudosa | +0.33 [+0.01, +0.66] | +0.18 [-0.20, +0.56] |
| sin_jk | +0.22 | indistinguible del ruido de entrenamiento | +0.39 | 0.10 | 3.78 | efecto | +0.46 [+0.08, +0.88] | +0.31 [-0.09, +0.72] |

## Archivos

`ejecuciones.csv`, `validacion_cruzada.csv`, `por_tamano.csv`, `sensibilidad.csv`, `ganador.csv`, `resumen.json`.
