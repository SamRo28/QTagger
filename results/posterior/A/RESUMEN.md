# Análisis posterior A: detección de desconocidos con Mahalanobis sobre las características WL

> **Análisis posterior** (sec. 7 del pre-registro): no estaba en el plan, no tiene veredictos ni corrección de Holm y no sustituye ninguna cifra de `results/final/`. Los intervalos del 95 % (bootstrap de grupos y semillas, D3) son descriptivos.

Especificación fijada antes de ejecutarlo: `ESPECIFICACION.md` (en esta carpeta). Protocolo `abierto`; características WL del finalista `linea_base_v1.wl.hist_gradient_boosting.algoritmo.r2` con h = 3 y 2048 columnas (al menos 5 circuitos), elegidas en los 5881 circuitos de train; umbral en el cuantil 0.95 de los 2190 conocidos de val. PCA: 128 dimensiones, 99.6 % de la varianza de train.

Filas: 2262 conocidos, 471 desconocidos y 106 circuitos −1 (sin variantes). GNN: media ± desviación de sus 10 semillas (`results/final/`); WL es determinista. Cifras en %.

| Cifra | GNN (Mahalanobis) | WL | WL + PCA 128 |
|---|---|---|---|
| AUROC | 98.8 ± 0.3 | 91.8 | 73.4 |
| Falsos aceptados | 0.2 ± 0.3 | 54.1 | 84.1 |
| Conocidos aceptados | 93.5 ± 0.5 | 94.3 | 93.6 |
| F1 «desconocido» (21 clases) | 86.4 ± 0.8 | 53.0 | 21.7 |
| Rechazo de los −1 | 94.0 ± 3.5 | 74.5 | 30.2 |

**Detección por algoritmo desconocido:**

| Algoritmo desconocido | Circuitos | GNN | WL | WL + PCA 128 |
|---|---|---|---|---|
| hhl | 188 | 99.7 ± 0.5 | 22.3 | 3.7 |
| hrs_cumulative_multiplier | 24 | 100.0 ± 0.0 | 95.8 | 0.0 |
| qwalk | 64 | 99.4 ± 2.0 | 39.1 | 12.5 |
| randomcircuit | 195 | 100.0 ± 0.0 | 64.6 | 30.8 |

Con variantes (552 desconocidos), falsos aceptados: GNN 0.2 ± 0.3, WL 54.2, WL + PCA 84.4.

**Diferencia de AUROC GNN − WL** (puntos; IC del 95 % con grupos y semillas de la GNN remuestreados, D3):

| Frente a | Diferencia | IC 95 % |
|---|---|---|
| WL | +7.00 | +5.23 a +8.91 |
| WL + PCA 128 | +25.36 | +21.08 a +29.68 |

**Regla de lectura** (fijada en `ESPECIFICACION.md`, solo con la especificación principal y el AUROC puntual): si el AUROC de WL queda a menos de 1 punto del de la GNN, o por encima, la detección de desconocidos no es mérito específico de la GNN.

AUROC WL − AUROC GNN = **-7.00 puntos**: **la representación de la GNN aporta**.
