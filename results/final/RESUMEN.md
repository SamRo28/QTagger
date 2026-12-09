# Fase 17: evaluación final

- Pre-registro: `docs/PLAN_ANALISIS.md`, etiqueta `preregistro-v1.1` (commit `0430cb607816`), idéntico byte a byte.
- Código: commit `81bb19e4686a`; dataset `dataset-v1.1` (huella `0f5f28fcf120`); equipo `rtx3050`, dispositivo `cuda`.
- Conjunto evaluado: **test**; accesos registrados en `results/accesos_test.log`: sí.
- Duración de este lanzamiento: 0.41 h.
- **Ejecución `20261209T130950+0000-69788fab` reanudada:** 3 lanzamientos (2026-12-09T13:09:50+00:00, 2026-12-09T15:35:29+00:00, 2026-12-09T16:40:02+00:00). Los relanzamientos son continuación de la misma ejecución, y así constan en `results/accesos_test.log` («(continuación)»); las predicciones se recalculan en cada lanzamiento. Semillas de explicabilidad hechas en un lanzamiento anterior y reutilizadas: 100, 101, 102, 103, 104, 105, 106.

Filas evaluadas por protocolo (papel):

- `abierto`: conocido 2802, desconocido 552, solo_familia 122
- `aleatorio`: conocido 2802, solo_familia 122
- `por_tamano`: conocido 2802, solo_familia 110
- `por_nivel`: conocido 997, solo_familia 49
- `oraculos_no_vistos`: conocido 1316

## Comparaciones principales (familia de Holm, sec. 2.2)

F1 macro de algoritmo (%). d̂ en puntos; intervalos sin ajustar; un modelo con semillas promedia sus semillas (D3).

| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | IC 95 % | IC 90 % | p | p̃ (Holm) | Estadístico | Práctico | Frase final | Hipótesis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | `aleatorio` | GNN − WL | 537 | 97.5 | 98.2 | -0.63 | -1.97 a 0.46 | -1.71 a 0.28 | 0.2432 | 0.4864 | sin diferencia significativa | no equivalente | **«no concluyente»** | no confirmada |
| C2 | `por_tamano` | GNN − WL | 548 | 99.2 | 98.9 | 0.30 | -0.50 a 1.23 | -0.37 a 1.06 | 0.4386 | 0.4864 | sin diferencia significativa | no equivalente | **«no concluyente»** | no confirmada |
| C3 | `aleatorio` | GNN − E7 | 537 | 97.5 | 55.7 | 41.81 | 39.44 a 44.99 | 39.89 a 44.51 | 0.0002 | 0.0006 | superior | no equivalente | **«superior»** | confirmada |

## Hipótesis secundarias (fuera de la familia de Holm, sec. 2.4)

**Secundarias:** el veredicto estadístico usa el p sin ajustar.

| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | IC 95 % | IC 90 % | p (sin ajustar) | Estadístico | Práctico | Frase final | Hipótesis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S-a | `por_nivel` | GNN − WL | 239 | 25.2 | 38.1 | -12.93 | -16.43 a -9.28 | -15.86 a -9.89 | 0.0002 | inferior | no equivalente | **«inferior»** | rechazada en la dirección contraria |
| S-b | `aleatorio` | GNN − WL (filas `mapped`) | 230 | 90.4 | 90.5 | -0.08 | -5.52 a 4.68 | -4.53 a 3.97 | 0.9773 | sin diferencia significativa | no equivalente | **«no concluyente»** | no confirmada |
| S-c | `aleatorio` | GNN − WL (12 clases) | 537 | 96.6 | 97.6 | -0.96 | -3.01 a 0.67 | -2.57 a 0.41 | 0.2386 | sin diferencia significativa | no equivalente | **«no concluyente»** | no confirmada |

## Comparaciones exploratorias

**Exploratorias:** sin Holm ni veredictos.

| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | IC 95 % | IC 90 % | p (sin ajustar) |
|---|---|---|---|---|---|---|---|---|---|
| E-f3-aleatorio | `aleatorio` | GNN − F3 | 537 | 97.5 | 83.2 | 14.34 | 12.59 a 17.52 | 12.97 a 17.02 | 0.0002 |
| E-f3-por_tamano | `por_tamano` | GNN − F3 | 548 | 99.2 | 81.7 | 17.52 | 15.94 a 20.12 | 16.27 a 19.71 | 0.0002 |
| E-f3-oraculos_no_vistos | `oraculos_no_vistos` | GNN − F3 | 312 | 99.8 | 95.4 | 4.36 | 2.95 a 5.89 | 3.19 a 5.61 | 0.0002 |
| E-f3-por_nivel | `por_nivel` | GNN − F3 | 239 | 25.2 | 23.3 | 1.93 | -1.98 a 6.70 | -1.32 a 5.87 | 0.3032 |
| E-wl-oraculos_no_vistos | `oraculos_no_vistos` | GNN − WL | 312 | 99.8 | 99.8 | -0.04 | -0.13 a 0.00 | -0.11 a 0.00 | 0.2816 |

## Métricas por protocolo (sec. 3)

Cabeza de algoritmo, %: media ± desviación entre semillas en el conjunto completo (WL, determinista: «—»), e IC 95 % de la media (grupos y semillas).

### `abierto`

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2262 | 96.7 ± 0.3 | 93.7 a 98.3 | 96.6 ± 0.2 | 98.5 ± 0.2 | 99.4 ± 0.1 | 98.4 ± 0.3 |

Cabeza de familia (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2368 | 98.0 ± 0.4 | 96.0 a 99.3 | 98.2 ± 0.3 | 99.2 ± 0.1 | 99.8 ± 0.1 | 98.7 ± 0.2 |

Variantes `solo_evaluacion` con clase (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 540 | 98.4 ± 0.1 | 95.5 a 99.9 | 98.1 ± 0.1 | 99.1 ± 0.2 | 99.7 ± 0.1 | 98.9 ± 0.2 |

Desgloses (exploratorios):

Desglose por `nivel` (F1 macro, media ± desviación):

| Valor | n | GNN |
|---|---|---|
| alg | 1536 | 98.1 ± 0.2 |
| indep | 261 | 90.9 ± 0.1 |
| mapped | 230 | 87.1 ± 2.3 |
| nativegates | 235 | 97.6 ± 0.9 |

Desglose por `tamano` (F1 macro, media ± desviación):

| Valor | n | GNN |
|---|---|---|
| 2 | 31 | 48.3 ± 4.8 |
| 3 | 27 | 86.2 ± 6.8 |
| 4 | 74 | 99.7 ± 0.5 |
| 5 | 47 | 95.3 ± 2.8 |
| 6 | 55 | 98.9 ± 0.7 |
| 7 | 53 | 99.6 ± 0.3 |
| 8 | 75 | 100.0 ± 0.0 |
| 9 | 68 | 99.1 ± 0.8 |
| 10 | 57 | 100.0 ± 0.0 |
| 11 | 78 | 99.6 ± 0.8 |
| 12 | 66 | 99.0 ± 0.4 |
| 13 | 74 | 99.5 ± 0.5 |
| 14 | 42 | 98.9 ± 1.0 |
| 15 | 69 | 100.0 ± 0.0 |
| 16 | 50 | 99.6 ± 1.1 |
| 17 | 62 | 99.4 ± 0.5 |
| 18 | 53 | 99.8 ± 0.6 |
| 19 | 29 | 100.0 ± 0.0 |
| 20 | 87 | 98.9 ± 0.0 |
| 21 | 49 | 99.9 ± 0.2 |
| 22 | 51 | 100.0 ± 0.0 |
| 23 | 57 | 100.0 ± 0.0 |
| 24 | 84 | 99.9 ± 0.2 |
| 25 | 81 | 99.2 ± 0.6 |
| 26 | 54 | 100.0 ± 0.0 |
| 27 | 78 | 100.0 ± 0.0 |
| 28 | 52 | 100.0 ± 0.0 |
| 29 | 47 | 99.6 ± 0.8 |
| 30 | 79 | 98.3 ± 0.9 |
| 31 | 37 | 99.7 ± 0.7 |
| 32 | 38 | 100.0 ± 0.0 |
| 33 | 64 | 100.0 ± 0.2 |
| 34 | 38 | 100.0 ± 0.0 |
| 35 | 24 | 98.1 ± 1.3 |
| 36 | 76 | 100.0 ± 0.0 |
| 37 | 60 | 99.4 ± 1.0 |
| 38 | 65 | 100.0 ± 0.0 |
| 39 | 38 | 100.0 ± 0.0 |
| 40 | 93 | 99.3 ± 0.6 |

Desglose por `familia` (F1 macro, media ± desviación):

| Valor | n | GNN |
|---|---|---|
| aritmetica | 28 | 100.0 ± 0.0 |
| oraculos | 1009 | 99.2 ± 0.3 |
| preparacion_estados | 81 | 100.0 ± 0.0 |
| protocolos | 36 | 99.9 ± 0.4 |
| qft_fase | 166 | 90.5 ± 0.7 |
| variacionales | 942 | 99.7 ± 0.3 |

Desglose por `grover_construccion_mcx` (F1 macro, media ± desviación):

| Valor | n | GNN |
|---|---|---|
| b95 | 36 | 100.0 ± 0.0 |
| directa | 3 | 100.0 ± 0.0 |
| m15 | 24 | 100.0 ± 0.0 |
| v-chain | 9 | 100.0 ± 0.0 |

Desglose por `dj_tipo_oraculo` (F1 macro, media ± desviación):

| Valor | n | GNN |
|---|---|---|
| constante | 28 | 98.5 ± 0.8 |
| lineal | 93 | 99.4 ± 0.5 |
| no_lineal | 198 | 100.0 ± 0.0 |

### `aleatorio`

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2262 | 97.5 ± 0.5 | 95.2 a 98.9 | 97.3 ± 0.5 | 99.1 ± 0.1 | 99.6 ± 0.1 | 99.0 ± 0.2 |
| WL | 1 | 2262 | 98.2 ± — | 96.1 a 99.4 | 98.0 ± — | 99.2 ± — | 99.6 ± — | 99.2 ± — |
| F3 | 10 | 2262 | 83.2 ± 0.3 | 79.1 a 85.5 | 84.2 ± 0.2 | 88.0 ± 0.1 | 98.7 ± 0.1 | 86.8 ± 0.1 |
| E7 | 10 | 2262 | 55.7 ± 0.3 | 52.1 a 58.1 | 57.9 ± 0.4 | 69.9 ± 0.3 | 91.3 ± 0.1 | 67.0 ± 0.3 |

Cabeza de familia (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2368 | 98.2 ± 0.4 | 96.0 a 99.5 | 98.2 ± 0.3 | 99.3 ± 0.1 | 99.8 ± 0.1 | 98.9 ± 0.2 |

Variantes `solo_evaluacion` con clase (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 540 | 99.1 ± 0.4 | 97.3 a 100.0 | 98.9 ± 0.4 | 99.4 ± 0.2 | 99.8 ± 0.0 | 99.3 ± 0.2 |
| WL | 1 | 540 | 98.6 ± — | 95.7 a 100.0 | 98.3 ± — | 99.4 ± — | 99.8 ± — | 99.4 ± — |
| F3 | 10 | 540 | 86.9 ± 0.6 | 81.8 a 90.5 | 87.1 ± 0.5 | 93.1 ± 0.3 | 99.6 ± 0.1 | 92.2 ± 0.3 |
| E7 | 10 | 540 | 55.7 ± 1.0 | 50.7 a 59.4 | 61.2 ± 1.2 | 67.6 ± 0.7 | 91.4 ± 0.3 | 64.6 ± 0.7 |

Desgloses (exploratorios):

Desglose por `nivel` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| alg | 1536 | 98.9 ± 0.3 | 99.0 ± — | 85.0 ± 0.3 | 55.0 ± 0.6 |
| indep | 261 | 90.9 ± 0.1 | 90.7 ± — | 75.2 ± 0.9 | 37.8 ± 0.3 |
| mapped | 230 | 90.4 ± 2.0 | 90.5 ± — | 56.0 ± 0.4 | 43.8 ± 0.5 |
| nativegates | 235 | 97.6 ± 0.9 | 99.1 ± — | 88.5 ± 0.6 | 54.8 ± 0.6 |

Desglose por `tamano` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| 2 | 31 | 63.7 ± 7.0 | 68.1 ± — | 44.2 ± 6.9 | 37.3 ± 3.4 |
| 3 | 27 | 90.6 ± 4.5 | 100.0 ± — | 51.7 ± 1.8 | 46.4 ± 0.0 |
| 4 | 74 | 99.7 ± 0.4 | 100.0 ± — | 92.8 ± 2.0 | 66.8 ± 1.5 |
| 5 | 47 | 99.3 ± 1.3 | 100.0 ± — | 67.0 ± 2.7 | 24.7 ± 2.7 |
| 6 | 55 | 99.9 ± 0.4 | 100.0 ± — | 73.2 ± 1.5 | 63.8 ± 1.7 |
| 7 | 53 | 99.9 ± 0.3 | 100.0 ± — | 97.2 ± 0.0 | 69.0 ± 2.8 |
| 8 | 75 | 100.0 ± 0.0 | 100.0 ± — | 86.9 ± 0.0 | 76.4 ± 2.5 |
| 9 | 68 | 99.2 ± 0.8 | 98.4 ± — | 87.3 ± 0.5 | 56.2 ± 2.0 |
| 10 | 57 | 100.0 ± 0.0 | 100.0 ± — | 87.9 ± 0.0 | 61.5 ± 3.2 |
| 11 | 78 | 99.6 ± 0.8 | 100.0 ± — | 89.5 ± 0.0 | 63.1 ± 0.8 |
| 12 | 66 | 99.6 ± 0.6 | 100.0 ± — | 79.2 ± 1.0 | 70.8 ± 1.1 |
| 13 | 74 | 99.7 ± 0.6 | 100.0 ± — | 94.7 ± 0.5 | 72.9 ± 1.0 |
| 14 | 42 | 98.9 ± 1.0 | 98.1 ± — | 90.5 ± 2.0 | 60.9 ± 0.6 |
| 15 | 69 | 100.0 ± 0.0 | 100.0 ± — | 86.7 ± 1.3 | 58.8 ± 1.8 |
| 16 | 50 | 100.0 ± 0.0 | 98.8 ± — | 77.2 ± 0.0 | 63.4 ± 2.7 |
| 17 | 62 | 99.5 ± 0.4 | 100.0 ± — | 91.5 ± 0.0 | 72.9 ± 2.7 |
| 18 | 53 | 99.6 ± 0.8 | 98.8 ± — | 91.1 ± 0.6 | 48.7 ± 1.8 |
| 19 | 29 | 100.0 ± 0.0 | 100.0 ± — | 97.7 ± 0.0 | 69.5 ± 4.1 |
| 20 | 87 | 99.0 ± 0.9 | 98.9 ± — | 79.5 ± 1.6 | 70.4 ± 0.4 |
| 21 | 49 | 100.0 ± 0.0 | 100.0 ± — | 90.9 ± 1.1 | 69.9 ± 1.6 |
| 22 | 51 | 100.0 ± 0.0 | 100.0 ± — | 91.5 ± 0.0 | 68.9 ± 2.4 |
| 23 | 57 | 100.0 ± 0.0 | 100.0 ± — | 98.0 ± 0.3 | 75.5 ± 0.6 |
| 24 | 84 | 100.0 ± 0.1 | 99.0 ± — | 90.5 ± 0.6 | 73.1 ± 1.6 |
| 25 | 81 | 100.0 ± 0.0 | 98.7 ± — | 94.2 ± 0.9 | 64.7 ± 3.2 |
| 26 | 54 | 100.0 ± 0.0 | 100.0 ± — | 93.9 ± 0.0 | 81.3 ± 0.3 |
| 27 | 78 | 100.0 ± 0.0 | 100.0 ± — | 83.4 ± 0.0 | 72.0 ± 1.1 |
| 28 | 52 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 89.8 ± 0.5 |
| 29 | 47 | 99.4 ± 0.9 | 100.0 ± — | 78.0 ± 0.0 | 56.8 ± 2.4 |
| 30 | 79 | 98.4 ± 0.8 | 100.0 ± — | 87.5 ± 0.0 | 74.7 ± 0.6 |
| 31 | 37 | 99.6 ± 0.9 | 100.0 ± — | 94.5 ± 0.0 | 88.0 ± 1.2 |
| 32 | 38 | 100.0 ± 0.0 | 100.0 ± — | 97.6 ± 0.0 | 95.6 ± 0.6 |
| 33 | 64 | 99.8 ± 0.5 | 100.0 ± — | 92.8 ± 0.0 | 86.3 ± 1.3 |
| 34 | 38 | 100.0 ± 0.0 | 100.0 ± — | 91.1 ± 2.1 | 81.8 ± 2.7 |
| 35 | 24 | 98.1 ± 1.3 | 97.2 ± — | 80.5 ± 1.9 | 65.3 ± 2.3 |
| 36 | 76 | 100.0 ± 0.0 | 100.0 ± — | 92.9 ± 1.0 | 73.0 ± 1.0 |
| 37 | 60 | 99.1 ± 1.0 | 100.0 ± — | 92.4 ± 0.0 | 86.2 ± 1.0 |
| 38 | 65 | 100.0 ± 0.0 | 100.0 ± — | 96.3 ± 0.0 | 80.3 ± 0.9 |
| 39 | 38 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 58.2 ± 2.7 |
| 40 | 93 | 99.3 ± 0.5 | 98.9 ± — | 95.1 ± 0.1 | 72.7 ± 2.2 |

Desglose por `familia` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| aritmetica | 28 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 95.5 ± 2.5 |
| oraculos | 1009 | 99.7 ± 0.2 | 99.6 ± — | 93.8 ± 0.1 | 83.7 ± 0.2 |
| preparacion_estados | 81 | 100.0 ± 0.0 | 100.0 ± — | 99.2 ± 0.8 | 69.6 ± 1.7 |
| protocolos | 36 | 99.7 ± 0.6 | 100.0 ± — | 97.1 ± 1.5 | 86.8 ± 0.9 |
| qft_fase | 166 | 92.5 ± 2.0 | 94.3 ± — | 60.2 ± 0.8 | 12.6 ± 0.5 |
| variacionales | 942 | 99.9 ± 0.1 | 100.0 ± — | 89.7 ± 0.2 | 76.1 ± 0.7 |

Desglose por `grover_construccion_mcx` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| b95 | 36 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| directa | 3 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| m15 | 24 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| v-chain | 9 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |

Desglose por `dj_tipo_oraculo` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| constante | 28 | 99.1 ± 1.0 | 100.0 ± — | 97.1 ± 1.0 | 82.3 ± 2.6 |
| lineal | 93 | 99.9 ± 0.2 | 100.0 ± — | 67.1 ± 0.0 | 37.4 ± 1.7 |
| no_lineal | 198 | 100.0 ± 0.0 | 100.0 ± — | 98.4 ± 0.2 | 86.7 ± 0.8 |

### `por_tamano`

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2254 | 99.2 ± 0.2 | 98.5 a 99.6 | 99.3 ± 0.1 | 99.7 ± 0.1 | 100.0 ± 0.0 | 99.6 ± 0.1 |
| WL | 1 | 2254 | 98.9 ± — | 97.9 a 99.5 | 99.1 ± — | 99.6 ± — | 100.0 ± — | 99.5 ± — |
| F3 | 10 | 2254 | 81.7 ± 0.9 | 78.9 a 83.2 | 82.5 ± 0.7 | 82.6 ± 0.4 | 93.1 ± 0.8 | 80.9 ± 0.5 |
| E7 | 10 | 2254 | 35.9 ± 0.6 | 32.8 a 38.1 | 39.3 ± 0.8 | 49.0 ± 0.9 | 87.0 ± 0.5 | 44.6 ± 1.0 |

Cabeza de familia (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 2350 | 99.6 ± 0.4 | 98.8 a 99.9 | 99.8 ± 0.2 | 99.9 ± 0.1 | 100.0 ± 0.0 | 99.8 ± 0.1 |

Variantes `solo_evaluacion` con clase (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 548 | 100.0 ± 0.0 | 100.0 a 100.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| WL | 1 | 548 | 100.0 ± — | 100.0 a 100.0 | 100.0 ± — | 100.0 ± — | 100.0 ± — | 100.0 ± — |
| F3 | 10 | 548 | 88.8 ± 2.7 | 85.9 a 91.4 | 91.2 ± 1.9 | 93.5 ± 0.4 | 99.5 ± 0.0 | 92.8 ± 0.5 |
| E7 | 10 | 548 | 23.6 ± 0.8 | 19.6 a 27.0 | 27.5 ± 1.6 | 28.7 ± 1.4 | 79.8 ± 2.1 | 22.3 ± 1.3 |

Desgloses (exploratorios):

Desglose por `nivel` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| alg | 1572 | 100.0 ± 0.0 | 100.0 ± — | 83.1 ± 1.7 | 37.0 ± 0.7 |
| indep | 276 | 100.0 ± 0.0 | 100.0 ± — | 76.6 ± 1.1 | 45.4 ± 0.6 |
| mapped | 179 | 92.9 ± 2.2 | 89.6 ± — | 66.5 ± 2.7 | 21.5 ± 0.8 |
| nativegates | 227 | 100.0 ± 0.0 | 100.0 ± — | 81.3 ± 0.9 | 40.4 ± 0.9 |

Desglose por `tamano` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| 12 | 15 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 13 | 30 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 33 | 5 | 100.0 ± 0.0 | 100.0 ± — | 93.3 ± 5.7 | 26.7 ± 14.1 |
| 34 | 5 | 100.0 ± 0.0 | 88.9 ± — | 88.9 ± 0.0 | 0.0 ± 0.0 |
| 35 | 332 | 98.9 ± 0.5 | 100.0 ± — | 85.0 ± 0.5 | 48.6 ± 0.4 |
| 36 | 412 | 99.4 ± 0.5 | 98.4 ± — | 81.8 ± 0.8 | 48.1 ± 0.5 |
| 37 | 328 | 99.8 ± 0.2 | 100.0 ± — | 77.2 ± 1.7 | 39.5 ± 1.6 |
| 38 | 402 | 98.8 ± 0.5 | 99.2 ± — | 81.1 ± 0.9 | 36.0 ± 0.7 |
| 39 | 322 | 98.7 ± 0.0 | 98.7 ± — | 76.6 ± 2.2 | 20.8 ± 2.3 |
| 40 | 403 | 99.1 ± 0.2 | 98.8 ± — | 75.0 ± 2.3 | 23.0 ± 1.1 |

Desglose por `familia` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| aritmetica | 27 | 100.0 ± 0.0 | 98.1 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| oraculos | 1030 | 99.9 ± 0.2 | 99.6 ± — | 94.1 ± 0.1 | 52.1 ± 1.2 |
| preparacion_estados | 81 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 61.8 ± 2.4 |
| protocolos | 36 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 78.6 ± 1.9 |
| qft_fase | 181 | 97.3 ± 0.5 | 97.6 ± — | 59.2 ± 2.8 | 4.9 ± 0.8 |
| variacionales | 899 | 100.0 ± 0.0 | 100.0 ± — | 81.2 ± 1.0 | 47.6 ± 1.4 |

Desglose por `grover_construccion_mcx` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| m15 | 15 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 0.0 ± 0.0 |
| v-chain | 30 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 0.0 ± 0.0 |

Desglose por `dj_tipo_oraculo` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| constante | 24 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| lineal | 117 | 100.0 ± 0.0 | 100.0 ± — | 50.0 ± 0.0 | 28.2 ± 6.5 |
| no_lineal | 207 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 88.7 ± 0.1 |

### `por_nivel`

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 457 | 25.2 ± 3.4 | 22.4 a 28.4 | 30.8 ± 3.3 | 42.9 ± 5.7 | 63.0 ± 3.7 | 40.1 ± 5.9 |
| WL | 1 | 457 | 38.1 ± — | 34.7 a 41.9 | 41.2 ± — | 55.4 ± — | 69.8 ± — | 53.5 ± — |
| F3 | 10 | 457 | 23.3 ± 1.0 | 19.8 a 26.6 | 24.1 ± 1.1 | 38.6 ± 0.6 | 60.3 ± 2.0 | 33.2 ± 0.7 |
| E7 | 10 | 457 | 9.9 ± 1.0 | 6.8 a 12.6 | 15.1 ± 0.8 | 9.7 ± 0.8 | 31.5 ± 1.1 | 6.1 ± 0.8 |

Cabeza de familia (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 489 | 39.5 ± 5.4 | 34.7 a 44.1 | 38.1 ± 4.5 | 72.1 ± 2.6 | 90.8 ± 1.8 | 43.8 ± 5.8 |

Variantes `solo_evaluacion` con clase (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 540 | 98.1 ± 0.2 | 95.1 a 99.7 | 97.9 ± 0.1 | 98.5 ± 0.1 | 99.8 ± 0.1 | 98.3 ± 0.2 |
| WL | 1 | 540 | 98.7 ± — | 96.4 a 99.8 | 98.6 ± — | 98.7 ± — | 99.6 ± — | 98.5 ± — |
| F3 | 10 | 540 | 87.3 ± 0.4 | 82.2 a 91.1 | 88.0 ± 0.3 | 93.4 ± 0.4 | 99.6 ± 0.1 | 92.6 ± 0.4 |
| E7 | 10 | 540 | 62.4 ± 0.3 | 57.9 a 65.7 | 64.3 ± 0.2 | 73.4 ± 0.3 | 92.9 ± 0.5 | 70.6 ± 0.3 |

Desgloses (lectura principal del protocolo: el desglose por nivel):

Desglose por `nivel` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| mapped | 225 | 16.4 ± 2.1 | 27.5 ± — | 12.4 ± 0.7 | 4.5 ± 1.1 |
| nativegates | 232 | 29.0 ± 5.3 | 40.6 ± — | 26.8 ± 1.8 | 14.7 ± 0.8 |

Desglose por `tamano` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| 2 | 15 | 27.4 ± 8.0 | 8.3 ± — | 24.4 ± 4.6 | 11.2 ± 7.1 |
| 3 | 8 | 60.6 ± 11.4 | 77.8 ± — | 34.6 ± 13.9 | 0.0 ± 0.0 |
| 4 | 20 | 45.3 ± 4.1 | 76.5 ± — | 42.9 ± 3.3 | 19.7 ± 5.6 |
| 5 | 14 | 56.1 ± 9.2 | 75.0 ± — | 47.9 ± 0.0 | 0.0 ± 0.0 |
| 6 | 12 | 30.3 ± 10.3 | 63.1 ± — | 25.0 ± 0.0 | 0.0 ± 0.0 |
| 7 | 8 | 19.0 ± 5.9 | 54.2 ± — | 20.5 ± 1.6 | 0.0 ± 0.0 |
| 8 | 14 | 47.5 ± 10.8 | 69.4 ± — | 43.3 ± 0.0 | 33.6 ± 7.7 |
| 9 | 16 | 55.5 ± 11.6 | 68.3 ± — | 30.9 ± 0.1 | 14.3 ± 0.0 |
| 10 | 10 | 48.7 ± 15.7 | 67.5 ± — | 14.3 ± 0.0 | 16.7 ± 0.0 |
| 11 | 8 | 55.1 ± 28.8 | 78.6 ± — | 54.6 ± 0.0 | 0.0 ± 0.0 |
| 12 | 13 | 44.2 ± 9.6 | 50.0 ± — | 38.3 ± 0.0 | 16.7 ± 0.0 |
| 13 | 12 | 38.2 ± 11.5 | 66.7 ± — | 47.3 ± 5.6 | 0.0 ± 0.0 |
| 14 | 13 | 38.4 ± 13.2 | 76.2 ± — | 47.6 ± 4.0 | 0.0 ± 0.0 |
| 15 | 11 | 33.9 ± 4.8 | 38.9 ± — | 37.8 ± 7.0 | 10.0 ± 3.5 |
| 16 | 13 | 38.8 ± 9.6 | 40.0 ± — | 39.8 ± 0.0 | 16.7 ± 0.0 |
| 17 | 11 | 35.7 ± 15.6 | 44.4 ± — | 16.7 ± 0.0 | 1.7 ± 5.3 |
| 18 | 18 | 50.7 ± 11.3 | 66.7 ± — | 47.3 ± 4.9 | 0.0 ± 0.0 |
| 19 | 10 | 41.0 ± 13.5 | 71.4 ± — | 66.7 ± 0.0 | 6.2 ± 6.6 |
| 20 | 15 | 40.8 ± 11.5 | 50.4 ± — | 22.1 ± 1.0 | 16.7 ± 0.0 |
| 21 | 8 | 54.5 ± 7.4 | 66.7 ± — | 61.7 ± 0.0 | 10.0 ± 0.0 |
| 22 | 16 | 34.0 ± 7.2 | 45.2 ± — | 19.0 ± 0.0 | 0.0 ± 0.0 |
| 23 | 13 | 66.6 ± 9.9 | 72.2 ± — | 50.0 ± 0.0 | 27.8 ± 0.0 |
| 24 | 13 | 31.5 ± 8.4 | 42.9 ± — | 14.3 ± 0.0 | 2.9 ± 6.0 |
| 25 | 14 | 31.4 ± 9.8 | 40.7 ± — | 29.6 ± 0.0 | 12.8 ± 1.4 |
| 26 | 4 | 25.8 ± 21.0 | 25.0 ± — | 25.0 ± 0.0 | 0.0 ± 0.0 |
| 27 | 16 | 39.5 ± 7.3 | 58.1 ± — | 24.7 ± 0.0 | 15.9 ± 0.0 |
| 28 | 15 | 39.0 ± 12.5 | 52.4 ± — | 37.4 ± 0.0 | 12.3 ± 0.8 |
| 29 | 12 | 32.4 ± 8.7 | 25.0 ± — | 23.8 ± 0.0 | 16.7 ± 0.0 |
| 30 | 9 | 38.0 ± 13.1 | 53.3 ± — | 13.3 ± 0.0 | 13.3 ± 0.0 |
| 31 | 10 | 36.0 ± 11.5 | 56.7 ± — | 25.6 ± 5.4 | 33.3 ± 0.0 |
| 32 | 19 | 51.3 ± 3.5 | 61.1 ± — | 61.1 ± 0.0 | 10.8 ± 8.3 |
| 33 | 2 | 86.7 ± 17.2 | 100.0 ± — | 100.0 ± 0.0 | 43.3 ± 38.7 |
| 34 | 2 | 86.7 ± 32.2 | 100.0 ± — | 100.0 ± 0.0 | 0.0 ± 0.0 |
| 35 | 6 | 62.1 ± 23.6 | 100.0 ± — | 55.6 ± 0.0 | 6.7 ± 14.1 |
| 36 | 17 | 34.9 ± 10.3 | 61.5 ± — | 30.7 ± 3.9 | 0.0 ± 0.0 |
| 37 | 4 | 57.3 ± 28.3 | 83.3 ± — | 33.3 ± 0.0 | 0.0 ± 0.0 |
| 38 | 11 | 38.1 ± 6.0 | 51.1 ± — | 40.8 ± 4.2 | 10.2 ± 0.8 |
| 39 | 11 | 46.2 ± 2.6 | 53.3 ± — | 44.4 ± 0.0 | 13.3 ± 0.0 |
| 40 | 14 | 37.1 ± 7.1 | 41.7 ± — | 23.7 ± 0.0 | 20.0 ± 2.6 |

Desglose por `familia` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| aritmetica | 8 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 56.8 ± 7.1 |
| oraculos | 36 | 43.0 ± 6.4 | 43.5 ± — | 49.4 ± 1.4 | 45.9 ± 4.1 |
| preparacion_estados | 36 | 20.2 ± 9.9 | 69.5 ± — | 15.4 ± 7.1 | 1.0 ± 3.0 |
| protocolos | 12 | 8.2 ± 21.1 | 66.7 ± — | 45.7 ± 9.0 | 0.0 ± 0.0 |
| qft_fase | 60 | 1.3 ± 3.5 | 2.9 ± — | 0.0 ± 0.0 | 6.5 ± 0.1 |
| variacionales | 305 | 52.0 ± 8.6 | 68.0 ± — | 40.7 ± 0.4 | 7.9 ± 1.4 |

### `oraculos_no_vistos`

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 995 | 99.8 ± 0.1 | 99.3 a 100.0 | 99.8 ± 0.1 | 99.6 ± 0.1 | 100.0 ± 0.0 | 99.5 ± 0.1 |
| WL | 1 | 995 | 99.8 ± — | 99.3 a 100.0 | 99.8 ± — | 99.7 ± — | 100.0 ± — | 99.6 ± — |
| F3 | 10 | 995 | 95.4 ± 0.1 | 93.8 a 96.8 | 95.4 ± 0.1 | 93.4 ± 0.2 | 99.9 ± 0.0 | 90.8 ± 0.2 |
| E7 | 10 | 995 | 89.6 ± 0.2 | 87.1 a 92.0 | 90.0 ± 0.2 | 85.7 ± 0.3 | 99.5 ± 0.0 | 79.7 ± 0.4 |

Variantes `solo_evaluacion` con clase (exploratoria):

| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | Top-3 | MCC |
|---|---|---|---|---|---|---|---|---|
| GNN | 10 | 321 | 98.7 ± 0.0 | 97.6 a 99.6 | 98.7 ± 0.0 | 98.1 ± 0.0 | 100.0 ± 0.0 | 97.3 ± 0.0 |
| WL | 1 | 321 | 98.7 ± — | 97.6 a 99.6 | 98.7 ± — | 98.1 ± — | 100.0 ± — | 97.3 ± — |
| F3 | 10 | 321 | 98.7 ± 0.0 | 97.6 a 99.6 | 98.7 ± 0.0 | 98.1 ± 0.0 | 99.6 ± 0.2 | 97.3 ± 0.0 |
| E7 | 10 | 321 | 93.7 ± 0.3 | 91.3 a 95.8 | 94.3 ± 0.2 | 91.6 ± 0.3 | 99.9 ± 0.2 | 88.1 ± 0.4 |

Desgloses (exploratorios):

Desglose por `nivel` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| alg | 929 | 99.8 ± 0.0 | 99.8 ± — | 95.5 ± 0.1 | 90.7 ± 0.2 |
| indep | 32 | 100.0 ± 0.0 | 100.0 ± — | 63.0 ± 0.0 | 59.8 ± 3.4 |
| mapped | 16 | 96.6 ± 5.0 | 100.0 ± — | 83.5 ± 0.0 | 59.1 ± 0.0 |
| nativegates | 18 | 100.0 ± 0.0 | 100.0 ± — | 92.2 ± 0.0 | 72.6 ± 3.0 |

Desglose por `tamano` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| 3 | 3 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 4 | 30 | 99.4 ± 1.5 | 100.0 ± — | 93.3 ± 0.0 | 81.5 ± 0.0 |
| 5 | 15 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 95.8 ± 0.0 |
| 6 | 53 | 100.0 ± 0.0 | 100.0 ± — | 98.2 ± 0.0 | 89.1 ± 1.0 |
| 7 | 37 | 100.0 ± 0.0 | 100.0 ± — | 92.0 ± 0.0 | 78.4 ± 1.8 |
| 8 | 16 | 76.8 ± 0.0 | 76.8 ± — | 76.8 ± 0.0 | 68.1 ± 0.0 |
| 9 | 49 | 100.0 ± 0.0 | 100.0 ± — | 94.1 ± 0.0 | 94.1 ± 0.0 |
| 10 | 32 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 75.5 ± 0.0 |
| 11 | 32 | 100.0 ± 0.0 | 100.0 ± — | 93.5 ± 0.0 | 80.6 ± 0.0 |
| 12 | 39 | 100.0 ± 0.0 | 100.0 ± — | 91.6 ± 0.0 | 75.4 ± 1.1 |
| 13 | 23 | 100.0 ± 0.0 | 100.0 ± — | 88.3 ± 0.0 | 66.4 ± 4.2 |
| 14 | 24 | 100.0 ± 0.0 | 100.0 ± — | 92.5 ± 0.0 | 92.5 ± 0.0 |
| 15 | 24 | 100.0 ± 0.0 | 100.0 ± — | 91.4 ± 0.0 | 87.3 ± 0.0 |
| 16 | 49 | 100.0 ± 0.0 | 100.0 ± — | 94.0 ± 0.0 | 91.4 ± 0.0 |
| 17 | 15 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 83.0 ± 3.2 |
| 18 | 24 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 19 | 24 | 100.0 ± 0.0 | 100.0 ± — | 92.7 ± 2.0 | 77.9 ± 2.8 |
| 20 | 18 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 91.1 ± 4.3 |
| 21 | 24 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 91.6 ± 0.0 |
| 22 | 32 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 92.1 ± 0.0 |
| 23 | 12 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 24 | 33 | 100.0 ± 0.0 | 100.0 ± — | 93.6 ± 0.0 | 93.6 ± 0.0 |
| 25 | 27 | 100.0 ± 0.0 | 100.0 ± — | 77.5 ± 0.0 | 75.1 ± 0.9 |
| 26 | 24 | 100.0 ± 0.0 | 100.0 ± — | 91.1 ± 0.0 | 84.6 ± 2.0 |
| 27 | 25 | 100.0 ± 0.0 | 100.0 ± — | 90.1 ± 0.0 | 83.1 ± 2.7 |
| 28 | 45 | 100.0 ± 0.0 | 100.0 ± — | 91.8 ± 0.0 | 85.7 ± 0.0 |
| 29 | 17 | 98.0 ± 3.2 | 100.0 ± — | 88.9 ± 10.7 | 75.7 ± 0.0 |
| 30 | 44 | 100.0 ± 0.0 | 100.0 ± — | 88.6 ± 0.0 | 76.2 ± 0.0 |
| 31 | 30 | 100.0 ± 0.0 | 100.0 ± — | 76.2 ± 0.0 | 71.8 ± 1.6 |
| 32 | 19 | 100.0 ± 0.0 | 100.0 ± — | 83.1 ± 0.0 | 75.0 ± 0.0 |
| 33 | 6 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 34 | 21 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 97.1 ± 0.0 |
| 35 | 21 | 100.0 ± 0.0 | 100.0 ± — | 89.3 ± 0.0 | 89.3 ± 0.0 |
| 36 | 26 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 85.8 ± 2.3 |
| 37 | 15 | 100.0 ± 0.0 | 100.0 ± — | 90.6 ± 3.4 | 86.6 ± 0.0 |
| 38 | 25 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 94.7 ± 8.6 |
| 39 | 21 | 100.0 ± 0.0 | 100.0 ± — | 90.4 ± 1.6 | 90.9 ± 2.2 |
| 40 | 21 | 100.0 ± 0.0 | 100.0 ± — | 85.9 ± 3.9 | 74.1 ± 3.6 |

Desglose por `familia` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| oraculos | 995 | 99.8 ± 0.1 | 99.8 ± — | 95.4 ± 0.1 | 89.6 ± 0.2 |

Desglose por `grover_construccion_mcx` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| b95 | 21 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| m15 | 30 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |
| v-chain | 21 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 100.0 ± 0.0 |

Desglose por `dj_tipo_oraculo` (F1 macro, media ± desviación):

| Valor | n | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| constante | 14 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 92.3 ± 0.0 |
| lineal | 87 | 98.2 ± 0.0 | 98.2 ± — | 57.0 ± 0.8 | 48.4 ± 1.0 |
| no_lineal | 207 | 100.0 ± 0.0 | 100.0 ± — | 100.0 ± 0.0 | 99.3 ± 0.3 |

## Ruido de la GNN (contexto, sec. 4)

σ combinada de la F1 macro de la GNN: **1.53 puntos** (45 grados de libertad; media de las varianzas entre semillas de `abierto`, `aleatorio`, `por_tamano`, `por_nivel`, `oraculos_no_vistos`). No decide ninguna comparación.

## Desconocidos (`abierto`, sec. 6)

- Conocidos evaluados: 2262; desconocidos: **471** (`hhl` 188, `hrs_cumulative_multiplier` 24, `qwalk` 64, `randomcircuit` 195); con variantes `solo_evaluacion`: 552; circuitos −1: 106.
- Detector por semilla con el train de `abierto` (5881 circuitos) y umbral sobre 2190 conocidos de val; los umbrales son los de la fase 16 (el reajuste los reproduce dentro de la tolerancia).
- Cifras: media ± desviación (10 semillas).

| Puntuación | AUROC | Falsos aceptados | Conocidos aceptados | F1 «desconocido» (21 clases) | Rechazo de los −1 |
|---|---|---|---|---|---|
| Mahalanobis (principal) | 98.8 ± 0.3 | 0.2 ± 0.3 | 93.5 ± 0.5 | 86.4 ± 0.8 | 94.0 ± 3.5 |
| Probabilidad máxima | 93.0 ± 3.3 | 24.2 ± 7.2 | 95.1 ± 0.3 | 75.8 ± 4.8 | 49.3 ± 12.8 |
| Energía | 93.0 ± 3.3 | 29.8 ± 12.3 | 94.6 ± 0.3 | 71.1 ± 7.9 | 46.2 ± 13.0 |

Tasa de detección por algoritmo desconocido (%, media ± desviación; IC 95 % de grupos y semillas):

| Algoritmo | Circuitos | Mahalanobis (principal) | Probabilidad máxima | Energía |
|---|---|---|---|---|
| `hhl` | 188 | 99.7 ± 0.5 (99.0 a 100.0) | 96.8 ± 3.8 (94.1 a 98.9) | 97.6 ± 4.0 (94.8 a 99.7) |
| `hrs_cumulative_multiplier` | 24 | 100.0 ± 0.0 (100.0 a 100.0) | 44.2 ± 25.3 (26.7 a 62.8) | 23.3 ± 22.7 (10.0 a 39.1) |
| `qwalk` | 64 | 99.4 ± 2.0 (97.4 a 100.0) | 73.3 ± 11.4 (62.5 a 82.5) | 54.7 ± 17.8 (38.8 a 70.4) |
| `randomcircuit` | 195 | 100.0 ± 0.0 (100.0 a 100.0) | 60.2 ± 12.3 (47.7 a 71.8) | 54.7 ± 23.3 (38.3 a 71.1) |

Acierto de familia (cabeza de familia, se detecten o no):

| Algoritmo | Circuitos | Grupos | Acierto (%) | IC 95 % |
|---|---|---|---|---|
| `hhl` | 188 | 38 | 80.0 ± 9.2 | 72.8 a 87.2 |
| `hrs_cumulative_multiplier` | 24 | 5 | 99.2 ± 1.8 | 96.4 a 100.0 |

Tabla secundaria: los desconocidos con sus variantes `solo_evaluacion` (falsos aceptados y detección por algoritmo, %):

| Puntuación | Desconocidos | Falsos aceptados | Detección por algoritmo |
|---|---|---|---|
| Mahalanobis (principal) | 552 | 0.2 ± 0.3 | `hhl` 99.7 ± 0.4; `hrs_cumulative_multiplier` 100.0 ± 0.0; `qwalk` 99.3 ± 2.2; `randomcircuit` 100.0 ± 0.0 |
| Probabilidad máxima | 552 | 23.4 ± 6.8 | `hhl` 97.3 ± 3.1; `hrs_cumulative_multiplier` 45.2 ± 27.8; `qwalk` 72.7 ± 10.8; `randomcircuit` 61.0 ± 12.3 |
| Energía | 552 | 29.0 ± 12.1 | `hhl` 98.0 ± 3.3; `hrs_cumulative_multiplier` 22.4 ± 24.3; `qwalk` 54.8 ± 16.7; `randomcircuit` 55.2 ± 23.4 |

Agrupación HDBSCAN de los circuitos rechazados por Mahalanobis (vectores blanqueados):

| Puntos | Grupos | Fracción de ruido (%) | Pureza (%) |
|---|---|---|---|
| 716.7 ± 11.7 | 14.4 ± 2.2 | 47.7 ± 6.4 | 91.6 ± 2.0 |

Quiénes son los rechazados por Mahalanobis (circuitos, media ± desviación):

| Desconocidos de verdad | Conocidos rechazados por error | Circuitos −1 |
|---|---|---|
| 470.0 ± 1.4 | 147.1 ± 10.2 | 99.6 ± 3.7 |

## Explicabilidad (`aleatorio`, sec. 5 y enmienda 2)

- Variantes etiquetadas (F7) con clase: **540** (sustituye a 556); bien clasificadas por las 10 semillas: **535**.
- Gradientes integrados: 0 repeticiones con más pasos; **0 excluidos** (0.0 %).
- Con bloque característico: **306** variantes (sustituye a 337); sin la etiqueta del bloque: {'bv': 8, 'cdkm_ripple_carry_adder': 2, 'dj': 16, 'grover': 2, 'simon': 5}.

### Comprobación de los detectores (enmienda 1)

La tabla de la fase 16 (sin modelo, en val de `abierto`), aplicada igual en la fase 17 (enmienda 1): solo los pares válidos entran en la comparación de patrones.

| Clase | Nivel | Patrón | Variantes | Con el patrón | % | Estado |
|---|---|---|---|---|---|---|
| ae | principal | US | 5 | 5 | 100.0 | válido |
| ae | principal | CE | 5 | 5 | 100.0 | válido |
| ae | principal | QPE | 5 | 5 | 100.0 | válido |
| dj | principal | US | 119 | 99 | 83.2 | detector no válido para esta clase |
| dj | principal | UNC | 119 | 0 | 0.0 | detector no válido para esta clase |
| ghz | principal | US | 9 | 0 | 0.0 | contradicción en la fuente |
| ghz | principal | CE | 9 | 9 | 100.0 | válido |
| graphstate | principal | US | 6 | 6 | 100.0 | válido |
| graphstate | principal | CE | 6 | 6 | 100.0 | válido |
| grover | principal | US | 26 | 6 | 23.1 | detector no válido para esta clase |
| grover | principal | CE | 26 | 26 | 100.0 | válido |
| grover | principal | UNC | 26 | 25 | 96.2 | válido |
| qaoa | principal | US | 29 | 29 | 100.0 | válido |
| qaoa | principal | CE | 29 | 29 | 100.0 | válido |
| qft | principal | US | 6 | 6 | 100.0 | válido |
| qftentangled | principal | US | 6 | 6 | 100.0 | válido |
| qftentangled | principal | CE | 6 | 6 | 100.0 | válido |
| qpeexact | principal | US | 6 | 6 | 100.0 | válido |
| qpeexact | principal | CE | 6 | 6 | 100.0 | válido |
| qpeexact | principal | QPE | 6 | 6 | 100.0 | válido |
| qpeinexact | principal | US | 6 | 6 | 100.0 | válido |
| qpeinexact | principal | CE | 6 | 6 | 100.0 | válido |
| qpeinexact | principal | QPE | 6 | 6 | 100.0 | válido |
| vqe_real_amp | principal | CE | 29 | 29 | 100.0 | válido |
| vqe_real_amp | principal | AE | 29 | 29 | 100.0 | válido |
| vqe_su2 | principal | CE | 29 | 0 | 0.0 | detector no válido para esta clase |
| vqe_su2 | principal | AE | 29 | 29 | 100.0 | válido |
| vqe_two_local | principal | CE | 29 | 29 | 100.0 | válido |
| vqe_two_local | principal | AE | 29 | 29 | 100.0 | válido |
| wstate | principal | CE | 6 | 6 | 100.0 | válido |
| bv | propia | US | 115 | 112 | 97.4 | válido |
| qnn | propia | US | 29 | 29 | 100.0 | válido |
| qnn | propia | CE | 29 | 29 | 100.0 | válido |
| qnn | propia | AE | 29 | 29 | 100.0 | válido |
| simon | propia | US | 60 | 2 | 3.3 | detector no válido para esta clase |
| simon | propia | CE | 60 | 60 | 100.0 | válido |
| superdense_coding | propia | CE | 6 | 6 | 100.0 | válido |

Presencia de cada firma por clase (% de variantes; esperadas o no). UNC sigue el algoritmo 2 de Shen et al. tal como lo describe el artículo, muy permisivo: cualquier capa de puertas autoinversas repetida más adelante ya cuenta, y por eso sale en todas las variantes de clases como qnn y vqe_two_local.

| Clase | Variantes | US | CE | AE | QPE | UNC |
|---|---|---|---|---|---|---|
| ae | 6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| bmw_quark_cardinality | 6 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| bv | 115 | 93.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| cdkm_ripple_carry_adder | 6 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| dj | 119 | 88.2 | 88.2 | 0.0 | 0.0 | 0.0 |
| ghz | 9 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| graphstate | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| grover | 26 | 30.8 | 100.0 | 0.0 | 0.0 | 96.2 |
| qaoa | 30 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qft | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qftentangled | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qnn | 30 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| qpeexact | 6 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| qpeinexact | 6 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| simon | 61 | 8.2 | 100.0 | 0.0 | 0.0 | 1.6 |
| superdense_coding | 6 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| vqe_real_amp | 30 | 0.0 | 100.0 | 100.0 | 0.0 | 3.3 |
| vqe_su2 | 30 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| vqe_two_local | 30 | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| wstate | 6 | 0.0 | 100.0 | 100.0 | 0.0 | 0.0 |

### Bloque característico: todos los circuitos

| Importancia | AUROC macro (%) | IC 95 % | Precisión k macro (%) | IC 95 % |
|---|---|---|---|---|
| gradientes_integrados | 57.7 | 54.9–60.1 | 58.8 | 56.4–61.0 |
| gnnexplainer | 62.4 | 59.4–64.4 | 48.1 | 45.5–50.3 |
| oclusion | 70.6 | 66.8–73.6 | 65.6 | 61.3–69.1 |
| aleatoria | 50.0 | 50.0–50.0 | 35.6 | 32.2–38.3 |
| todas_cnot | 61.7 | 60.3–63.5 | 59.0 | 54.6–62.5 |
| instrucciones_multicubit | 50.6 | 48.5–53.3 | 36.6 | 32.4–40.2 |

### Bloque característico: solo bien clasificados

| Importancia | AUROC macro (%) | IC 95 % | Precisión k macro (%) | IC 95 % |
|---|---|---|---|---|
| gradientes_integrados | 57.5 | 54.8–60.2 | 58.3 | 56.1–60.2 |
| gnnexplainer | 62.2 | 59.3–64.4 | 47.6 | 45.0–49.6 |
| oclusion | 70.7 | 66.7–73.7 | 65.6 | 61.1–69.1 |
| aleatoria | 50.0 | 50.0–50.0 | 35.1 | 31.5–37.7 |
| todas_cnot | 61.2 | 60.1–62.4 | 58.0 | 53.5–61.7 |
| instrucciones_multicubit | 49.6 | 48.0–51.1 | 35.5 | 31.6–38.7 |

Desviación entre semillas (macro, todos los circuitos):

- gradientes_integrados (10 semillas): AUROC 57.7 ± 6.9; precisión 52.8 ± 3.8
- gnnexplainer (3 semillas): AUROC 55.7 ± 3.7; precisión 43.7 ± 4.1
- oclusion (10 semillas): AUROC 63.3 ± 7.7; precisión 56.8 ± 10.8

**Lectura (exploratoria, sec. 5.3):** una atribución «localiza el bloque característico» si el intervalo del 95 % de su AUROC macro queda por encima de las dos referencias (aleatoria y todas las CNOT).

- gradientes_integrados: no localiza el bloque (IC 95 % desde 54.9; aleatoria 50.0 (por encima), todas_cnot 61.7 (no por encima)).
- gnnexplainer: no localiza el bloque (IC 95 % desde 59.4; aleatoria 50.0 (por encima), todas_cnot 61.7 (no por encima)).
- oclusion: sí localiza el bloque (IC 95 % desde 66.8; aleatoria 50.0 (por encima), todas_cnot 61.7 (por encima)).

Observaciones para leer la tabla (no cambian el método):

- Si los gradientes integrados no quedan por encima de «todas las CNOT», no superan una referencia trivial que solo mira el tipo de puerta.
- La oclusión puntúa bloques F7 enteros (quita todas las puertas de una etiqueta) y el objetivo, el bloque característico, también es un bloque F7: todas sus puertas reciben el mismo valor. Su ventaja sobre los métodos que puntúan cada puerta se debe en parte a esa coincidencia de unidad.

### Motivos (todos)

- **ae**: [#1](explicabilidad/motivos/todos_ae_1.svg) 5 circ. CE; [#2](explicabilidad/motivos/todos_ae_2.svg) 4 circ. AE; [#3](explicabilidad/motivos/todos_ae_3.svg) 4 circ. QPE
- **bmw_quark_cardinality**: [#1](explicabilidad/motivos/todos_bmw_quark_cardinality_1.svg) 6 circ. CE; [#2](explicabilidad/motivos/todos_bmw_quark_cardinality_2.svg) 4 circ. —; [#3](explicabilidad/motivos/todos_bmw_quark_cardinality_3.svg) 4 circ. CE
- **bv**: [#1](explicabilidad/motivos/todos_bv_1.svg) 50 circ. CE; [#2](explicabilidad/motivos/todos_bv_2.svg) 41 circ. CE,US; [#3](explicabilidad/motivos/todos_bv_3.svg) 14 circ. CE
- **cdkm_ripple_carry_adder**: [#1](explicabilidad/motivos/todos_cdkm_ripple_carry_adder_1.svg) 4 circ. UNC; [#2](explicabilidad/motivos/todos_cdkm_ripple_carry_adder_2.svg) 4 circ. UNC; [#3](explicabilidad/motivos/todos_cdkm_ripple_carry_adder_3.svg) 4 circ. UNC
- **dj**: [#1](explicabilidad/motivos/todos_dj_1.svg) 77 circ. —; [#2](explicabilidad/motivos/todos_dj_2.svg) 12 circ. CE; [#3](explicabilidad/motivos/todos_dj_3.svg) 12 circ. CE
- **ghz**: [#1](explicabilidad/motivos/todos_ghz_1.svg) 3 circ. —; [#2](explicabilidad/motivos/todos_ghz_2.svg) 2 circ. —; [#3](explicabilidad/motivos/todos_ghz_3.svg) 1 circ. —
- **graphstate**: [#1](explicabilidad/motivos/todos_graphstate_1.svg) 6 circ. CE; [#2](explicabilidad/motivos/todos_graphstate_2.svg) 4 circ. CE; [#3](explicabilidad/motivos/todos_graphstate_3.svg) 3 circ. —
- **grover**: [#1](explicabilidad/motivos/todos_grover_1.svg) 20 circ. —; [#2](explicabilidad/motivos/todos_grover_2.svg) 17 circ. UNC; [#3](explicabilidad/motivos/todos_grover_3.svg) 17 circ. CE,UNC
- **qaoa**: [#1](explicabilidad/motivos/todos_qaoa_1.svg) 20 circ. CE,US; [#2](explicabilidad/motivos/todos_qaoa_2.svg) 19 circ. CE,US; [#3](explicabilidad/motivos/todos_qaoa_3.svg) 12 circ. —
- **qft**: [#1](explicabilidad/motivos/todos_qft_1.svg) 5 circ. —; [#2](explicabilidad/motivos/todos_qft_2.svg) 4 circ. CE,US; [#3](explicabilidad/motivos/todos_qft_3.svg) 4 circ. —
- **qftentangled**: [#1](explicabilidad/motivos/todos_qftentangled_1.svg) 4 circ. —; [#2](explicabilidad/motivos/todos_qftentangled_2.svg) 4 circ. —; [#3](explicabilidad/motivos/todos_qftentangled_3.svg) 2 circ. CE,US
- **qnn**: [#1](explicabilidad/motivos/todos_qnn_1.svg) 13 circ. AE; [#2](explicabilidad/motivos/todos_qnn_2.svg) 9 circ. AE,CE; [#3](explicabilidad/motivos/todos_qnn_3.svg) 9 circ. AE,CE
- **qpeexact**: [#1](explicabilidad/motivos/todos_qpeexact_1.svg) 6 circ. QPE; [#2](explicabilidad/motivos/todos_qpeexact_2.svg) 4 circ. —; [#3](explicabilidad/motivos/todos_qpeexact_3.svg) 3 circ. CE,QPE
- **qpeinexact**: [#1](explicabilidad/motivos/todos_qpeinexact_1.svg) 5 circ. QPE; [#2](explicabilidad/motivos/todos_qpeinexact_2.svg) 3 circ. CE,QPE; [#3](explicabilidad/motivos/todos_qpeinexact_3.svg) 3 circ. CE,US
- **simon**: [#1](explicabilidad/motivos/todos_simon_1.svg) 10 circ. —; [#2](explicabilidad/motivos/todos_simon_2.svg) 6 circ. CE; [#3](explicabilidad/motivos/todos_simon_3.svg) 6 circ. CE
- **superdense_coding**: [#1](explicabilidad/motivos/todos_superdense_coding_1.svg) 3 circ. UNC; [#2](explicabilidad/motivos/todos_superdense_coding_2.svg) 3 circ. UNC; [#3](explicabilidad/motivos/todos_superdense_coding_3.svg) 1 circ. UNC
- **vqe_real_amp**: [#1](explicabilidad/motivos/todos_vqe_real_amp_1.svg) 18 circ. AE,CE; [#2](explicabilidad/motivos/todos_vqe_real_amp_2.svg) 11 circ. CE; [#3](explicabilidad/motivos/todos_vqe_real_amp_3.svg) 7 circ. AE,CE
- **vqe_su2**: [#1](explicabilidad/motivos/todos_vqe_su2_1.svg) 14 circ. AE; [#2](explicabilidad/motivos/todos_vqe_su2_2.svg) 14 circ. AE; [#3](explicabilidad/motivos/todos_vqe_su2_3.svg) 14 circ. AE
- **vqe_two_local**: [#1](explicabilidad/motivos/todos_vqe_two_local_1.svg) 25 circ. AE; [#2](explicabilidad/motivos/todos_vqe_two_local_2.svg) 21 circ. AE,CE; [#3](explicabilidad/motivos/todos_vqe_two_local_3.svg) 14 circ. AE,CE
- **wstate**: [#1](explicabilidad/motivos/todos_wstate_1.svg) 6 circ. AE,CE; [#2](explicabilidad/motivos/todos_wstate_2.svg) 5 circ. AE,CE; [#3](explicabilidad/motivos/todos_wstate_3.svg) 4 circ. —

Patrones esperados en los 3 motivos más frecuentes, nivel principal:

- ae: esperados US, CE, QPE; en motivos CE, QPE; no esperados AE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos CE, US; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE, US; no esperados —
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

Patrones esperados en los 3 motivos más frecuentes, nivel secundario (incluye asignaciones propias):

- ae: esperados US, CE, QPE; en motivos CE, QPE; no esperados AE
- bv: esperados US; en motivos US; no esperados CE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos CE, US; no esperados —
- qnn: esperados US, CE, AE; en motivos AE, CE; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE, US; no esperados —
- simon: esperados CE; en motivos CE; no esperados —; excluidos (US: detector no válido para esta clase)
- superdense_coding: esperados CE; en motivos —; no esperados UNC
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

### Motivos (bien clasificados)

- **ae**: [#1](explicabilidad/motivos/bien_clasificados_ae_1.svg) 5 circ. CE; [#2](explicabilidad/motivos/bien_clasificados_ae_2.svg) 4 circ. AE; [#3](explicabilidad/motivos/bien_clasificados_ae_3.svg) 4 circ. QPE
- **bmw_quark_cardinality**: [#1](explicabilidad/motivos/bien_clasificados_bmw_quark_cardinality_1.svg) 6 circ. CE; [#2](explicabilidad/motivos/bien_clasificados_bmw_quark_cardinality_2.svg) 4 circ. —; [#3](explicabilidad/motivos/bien_clasificados_bmw_quark_cardinality_3.svg) 4 circ. CE
- **bv**: [#1](explicabilidad/motivos/bien_clasificados_bv_1.svg) 50 circ. CE; [#2](explicabilidad/motivos/bien_clasificados_bv_2.svg) 41 circ. CE,US; [#3](explicabilidad/motivos/bien_clasificados_bv_3.svg) 14 circ. CE
- **cdkm_ripple_carry_adder**: [#1](explicabilidad/motivos/bien_clasificados_cdkm_ripple_carry_adder_1.svg) 4 circ. UNC; [#2](explicabilidad/motivos/bien_clasificados_cdkm_ripple_carry_adder_2.svg) 4 circ. UNC; [#3](explicabilidad/motivos/bien_clasificados_cdkm_ripple_carry_adder_3.svg) 4 circ. UNC
- **dj**: [#1](explicabilidad/motivos/bien_clasificados_dj_1.svg) 77 circ. —; [#2](explicabilidad/motivos/bien_clasificados_dj_2.svg) 12 circ. CE; [#3](explicabilidad/motivos/bien_clasificados_dj_3.svg) 12 circ. CE
- **ghz**: [#1](explicabilidad/motivos/bien_clasificados_ghz_1.svg) 3 circ. —; [#2](explicabilidad/motivos/bien_clasificados_ghz_2.svg) 2 circ. —; [#3](explicabilidad/motivos/bien_clasificados_ghz_3.svg) 1 circ. —
- **graphstate**: [#1](explicabilidad/motivos/bien_clasificados_graphstate_1.svg) 6 circ. CE; [#2](explicabilidad/motivos/bien_clasificados_graphstate_2.svg) 4 circ. CE; [#3](explicabilidad/motivos/bien_clasificados_graphstate_3.svg) 3 circ. —
- **grover**: [#1](explicabilidad/motivos/bien_clasificados_grover_1.svg) 20 circ. —; [#2](explicabilidad/motivos/bien_clasificados_grover_2.svg) 17 circ. UNC; [#3](explicabilidad/motivos/bien_clasificados_grover_3.svg) 17 circ. CE,UNC
- **qaoa**: [#1](explicabilidad/motivos/bien_clasificados_qaoa_1.svg) 20 circ. CE,US; [#2](explicabilidad/motivos/bien_clasificados_qaoa_2.svg) 19 circ. CE,US; [#3](explicabilidad/motivos/bien_clasificados_qaoa_3.svg) 12 circ. —
- **qft**: [#1](explicabilidad/motivos/bien_clasificados_qft_1.svg) 5 circ. —; [#2](explicabilidad/motivos/bien_clasificados_qft_2.svg) 4 circ. CE,US; [#3](explicabilidad/motivos/bien_clasificados_qft_3.svg) 4 circ. —
- **qftentangled**: [#1](explicabilidad/motivos/bien_clasificados_qftentangled_1.svg) 4 circ. —; [#2](explicabilidad/motivos/bien_clasificados_qftentangled_2.svg) 4 circ. —; [#3](explicabilidad/motivos/bien_clasificados_qftentangled_3.svg) 2 circ. CE,US
- **qnn**: [#1](explicabilidad/motivos/bien_clasificados_qnn_1.svg) 13 circ. AE; [#2](explicabilidad/motivos/bien_clasificados_qnn_2.svg) 9 circ. AE,CE; [#3](explicabilidad/motivos/bien_clasificados_qnn_3.svg) 9 circ. AE,CE
- **qpeexact**: [#1](explicabilidad/motivos/bien_clasificados_qpeexact_1.svg) 5 circ. QPE; [#2](explicabilidad/motivos/bien_clasificados_qpeexact_2.svg) 4 circ. —; [#3](explicabilidad/motivos/bien_clasificados_qpeexact_3.svg) 3 circ. CE,QPE
- **qpeinexact**: [#1](explicabilidad/motivos/bien_clasificados_qpeinexact_1.svg) 5 circ. QPE; [#2](explicabilidad/motivos/bien_clasificados_qpeinexact_2.svg) 3 circ. CE,QPE; [#3](explicabilidad/motivos/bien_clasificados_qpeinexact_3.svg) 3 circ. CE,US
- **simon**: [#1](explicabilidad/motivos/bien_clasificados_simon_1.svg) 10 circ. —; [#2](explicabilidad/motivos/bien_clasificados_simon_2.svg) 6 circ. CE; [#3](explicabilidad/motivos/bien_clasificados_simon_3.svg) 6 circ. CE
- **superdense_coding**: [#1](explicabilidad/motivos/bien_clasificados_superdense_coding_1.svg) 3 circ. UNC; [#2](explicabilidad/motivos/bien_clasificados_superdense_coding_2.svg) 3 circ. UNC; [#3](explicabilidad/motivos/bien_clasificados_superdense_coding_3.svg) 1 circ. UNC
- **vqe_real_amp**: [#1](explicabilidad/motivos/bien_clasificados_vqe_real_amp_1.svg) 18 circ. AE,CE; [#2](explicabilidad/motivos/bien_clasificados_vqe_real_amp_2.svg) 11 circ. CE; [#3](explicabilidad/motivos/bien_clasificados_vqe_real_amp_3.svg) 7 circ. AE,CE
- **vqe_su2**: [#1](explicabilidad/motivos/bien_clasificados_vqe_su2_1.svg) 14 circ. AE; [#2](explicabilidad/motivos/bien_clasificados_vqe_su2_2.svg) 14 circ. AE; [#3](explicabilidad/motivos/bien_clasificados_vqe_su2_3.svg) 14 circ. AE
- **vqe_two_local**: [#1](explicabilidad/motivos/bien_clasificados_vqe_two_local_1.svg) 25 circ. AE; [#2](explicabilidad/motivos/bien_clasificados_vqe_two_local_2.svg) 21 circ. AE,CE; [#3](explicabilidad/motivos/bien_clasificados_vqe_two_local_3.svg) 14 circ. AE,CE
- **wstate**: [#1](explicabilidad/motivos/bien_clasificados_wstate_1.svg) 6 circ. AE,CE; [#2](explicabilidad/motivos/bien_clasificados_wstate_2.svg) 5 circ. AE,CE; [#3](explicabilidad/motivos/bien_clasificados_wstate_3.svg) 4 circ. —

Patrones esperados en los 3 motivos más frecuentes, nivel principal:

- ae: esperados US, CE, QPE; en motivos CE, QPE; no esperados AE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos CE, US; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE, US; no esperados —
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

Patrones esperados en los 3 motivos más frecuentes, nivel secundario (incluye asignaciones propias):

- ae: esperados US, CE, QPE; en motivos CE, QPE; no esperados AE
- bv: esperados US; en motivos US; no esperados CE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos CE, US; no esperados —
- qnn: esperados US, CE, AE; en motivos AE, CE; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE, US; no esperados —
- simon: esperados CE; en motivos CE; no esperados —; excluidos (US: detector no válido para esta clase)
- superdense_coding: esperados CE; en motivos —; no esperados UNC
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE
