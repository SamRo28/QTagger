# Búsqueda de hiperparámetros de la GNN: gnn_aleatorio_v1 (fase 12)

Validación cruzada de 5 bloques sobre train + val de `aleatorio`, 1 semilla por bloque; objetivo = F1 macro medio de algoritmo. **Sin test.** Generado con `qcclass informe-busqueda-gnn` (solo lectura de Optuna y MLflow).

## Resumen

- Intentos: 54 (complete 29, fail 4, pruned 21); terminados (completos + recortados): 50.
- Del primer intento al último: 66.7 h (2026-11-25T23:21:16 → 2026-11-28T18:00:37).
- **Configuración elegida: intento 19** (mejor media de F1 macro de algoritmo, la regla del plan): 97.91 ± 0.61 %; familia 98.96 %.
- **Meseta**: 18 intentos completos a menos de una desviación entre bloques del mejor (≥ 97.30 %): 19, 15, 38, 41, 48, 28, 24, 20, 14, 26, 12, 13, 31, 30, 29, 21, 27, 8. La regla de selección no cambia; el empate se documenta.

## Tiempo real por equipo

| Equipo | Completos | Recortados | Fallidos | Horas en intentos | Último fin |
|---|---|---|---|---|---|
| m1pro | 6 | 0 | 1 | 60.8 | 2026-11-28T12:12:24 |
| rtx3050 | 22 | 21 | 3 | 66.3 | 2026-11-28T18:00:37 |

Fallidos (detalle en `historial.csv`; causas en `docs/DECISIONES.md`): 0 (rtx3050, error, 10.9 h); 16 (rtx3050, error, 7.9 h); 18 (rtx3050, error, 0.0 h); 42 (m1pro, techo_tiempo, 0.0 h).

## Diez mejores intentos completos

| Intento | Equipo | Configuración | F1 alg. (%) | F1 fam. (%) | Horas |
|---|---|---|---|---|---|
| 19 | rtx3050 | GINE 128×5, media+máx., 100 ép. | 97.91 ± 0.61 | 98.96 | 1.91 |
| 15 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.87 ± 0.80 | 98.93 | 2.61 |
| 38 | rtx3050 | GINE 128×5, media+máx., 100 ép. | 97.86 ± 0.64 | 99.10 | 1.92 |
| 41 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.80 ± 0.80 | 99.02 | 2.60 |
| 48 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.79 ± 0.79 | 99.03 | 2.60 |
| 28 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.75 ± 0.84 | 98.90 | 2.63 |
| 24 | rtx3050 | GINE 128×5, media+máx., 100 ép. | 97.73 ± 0.71 | 98.94 | 1.92 |
| 20 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.71 ± 0.80 | 98.98 | 2.59 |
| 14 | rtx3050 | GINE 128×6, media+máx., 100 ép. | 97.67 ± 0.73 | 98.80 | 2.61 |
| 26 | rtx3050 | GINE 128×4, media+máx., 100 ép. | 97.65 ± 0.77 | 98.85 | 1.59 |

## Importancia de los hiperparámetros (fANOVA, intentos completos)

| Hiperparámetro | Algoritmo | Familia |
|---|---|---|
| agregacion | 0.387 | 0.089 |
| dim | 0.180 | 0.294 |
| tasa_aprendizaje | 0.105 | 0.267 |
| epocas | 0.104 | 0.025 |
| dropout | 0.079 | 0.119 |
| tipo_capa | 0.056 | 0.044 |
| lambda_familia | 0.049 | 0.050 |
| nodo_virtual | 0.029 | 0.035 |
| capas | 0.010 | 0.059 |
| regularizacion_pesos | 0.001 | 0.017 |

Con los intentos de TPE concentrados en GINE 128 con media + máximo, la importancia mide sobre todo lo que separa las primeras configuraciones (aleatorias) de las últimas; no es una medida causal.

## Intento 19: predicciones fuera de bloque

F1 macro de algoritmo 97.90 % [97.26, 98.44] (bootstrap de grupos), n = 8071, 1755 grupos. Detalle en `mejor_intento.md`.

| Clase | Precisión | Exhaustividad | F1 | Soporte |
|---|---|---|---|---|
| qpeinexact | 85.5 | 91.9 | 88.6 | 173 |
| qpeexact | 93.3 | 88.9 | 91.0 | 171 |
| qft | 96.4 | 97.9 | 97.2 | 194 |
| qftentangled | 99.0 | 96.0 | 97.5 | 200 |
| superdense_coding | 98.5 | 97.5 | 98.0 | 198 |
| vqe_two_local | 97.9 | 98.2 | 98.1 | 627 |
| bmw_quark_cardinality | 97.7 | 98.5 | 98.1 | 264 |
| vqe_real_amp | 98.0 | 98.8 | 98.4 | 655 |
| qaoa | 98.9 | 98.1 | 98.5 | 526 |
| grover | 99.0 | 98.5 | 98.7 | 393 |
| wstate | 100.0 | 97.6 | 98.8 | 165 |
| simon | 99.0 | 99.2 | 99.1 | 496 |
| dj | 99.3 | 99.1 | 99.2 | 675 |
| ae | 99.3 | 99.3 | 99.3 | 150 |
| bv | 99.1 | 99.7 | 99.4 | 665 |
| graphstate | 99.2 | 100.0 | 99.6 | 128 |
| cdkm_ripple_carry_adder | 100.0 | 99.3 | 99.7 | 146 |
| ghz | 99.3 | 100.0 | 99.7 | 149 |
| qnn | 99.8 | 99.5 | 99.7 | 1048 |
| vqe_su2 | 99.7 | 99.6 | 99.7 | 1048 |

**Punto de control (contingencia).** ninguna clase por debajo de F1 0,5; diferencia con la mejor línea base (wl (hist_gradient_boosting)): +0.15 puntos (umbral −2). No se activa.

## Comparación con los finalistas de la línea base (EXPLORATORIA)

Mismas predicciones fuera de bloque (n = 8071 circuitos con clase de algoritmo). Diferencia = GNN − finalista, en puntos de F1 macro, con bootstrap pareado por grupos (10000 remuestreos, IC 95 %). Sin corrección por comparaciones múltiples: es exploratoria; las comparaciones confirmatorias son las del pre-registro (fase 14), en test.

### e7 (random_forest)

| Ámbito | n | GNN (%) | Finalista (%) | Diferencia (puntos) [IC] | p |
|---|---|---|---|---|---|
| global | 8071 | 97.90 | 57.45 | +40.45 [+39.00, +42.11] | 0.000 |
| nivel alg | 4955 | 98.96 | 56.83 | +42.13 [+40.46, +44.07] | 0.000 |
| nivel indep | 1106 | 94.49 | 48.29 | +46.20 [+40.14, +54.36] | 0.000 |
| nivel mapped | 991 | 90.06 | 45.16 | +44.91 [+40.29, +49.31] | 0.000 |
| nivel nativegates | 1019 | 97.32 | 51.09 | +46.23 [+42.28, +50.84] | 0.000 |

F1 por clase, GNN − finalista (puntos): las tres menores grover +2.5, qnn +5.5, simon +9.1; las tres mayores qft +94.5, qftentangled +91.0, qpeinexact +77.9. Tabla completa en `comparacion_linea_base.csv`.

### f3 (random_forest)

| Ámbito | n | GNN (%) | Finalista (%) | Diferencia (puntos) [IC] | p |
|---|---|---|---|---|---|
| global | 8071 | 97.90 | 84.78 | +13.12 [+12.15, +14.28] | 0.000 |
| nivel alg | 4955 | 98.96 | 86.06 | +12.90 [+11.63, +14.34] | 0.000 |
| nivel indep | 1106 | 94.49 | 71.71 | +22.79 [+13.98, +28.79] | 0.000 |
| nivel mapped | 991 | 90.06 | 60.78 | +29.29 [+24.33, +33.35] | 0.000 |
| nivel nativegates | 1019 | 97.32 | 87.25 | +10.08 [+6.39, +15.35] | 0.000 |

F1 por clase, GNN − finalista (puntos): las tres menores qnn -0.2, simon +0.5, vqe_two_local +1.2; las tres mayores qpeexact +51.5, qpeinexact +44.0, vqe_real_amp +39.0. Tabla completa en `comparacion_linea_base.csv`.

### wl (hist_gradient_boosting)

| Ámbito | n | GNN (%) | Finalista (%) | Diferencia (puntos) [IC] | p |
|---|---|---|---|---|---|
| global | 8071 | 97.90 | 97.75 | +0.15 [-0.31, +0.64] | 0.530 |
| nivel alg | 4955 | 98.96 | 98.99 | -0.04 [-0.44, +0.30] | 0.876 |
| nivel indep | 1106 | 94.49 | 82.75 | +11.74 [-1.36, +16.35] | 0.208 |
| nivel mapped | 991 | 90.06 | 86.01 | +4.05 [-0.94, +10.34] | 0.117 |
| nivel nativegates | 1019 | 97.32 | 95.44 | +1.88 [-1.71, +6.76] | 0.292 |

F1 por clase, GNN − finalista (puntos): las tres menores qpeinexact -2.8, qaoa -1.0, ae -0.7; las tres mayores cdkm_ripple_carry_adder +2.1, qft +1.0, superdense_coding +1.0. Tabla completa en `comparacion_linea_base.csv`.

## Archivos

`historial.csv`, `importancia.csv`, `coordenadas_paralelas.csv`, `tiempos.csv`, `modelo_tiempo.csv`, `mejor_intento.{json,md}`, `comparacion_linea_base.{json,csv}`, `figuras/*.png`.
