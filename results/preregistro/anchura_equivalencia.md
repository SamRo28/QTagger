# Anchura esperada del intervalo GNN − WL (pre-registro, D6)

Predicciones fuera de bloque de la validación cruzada de `aleatorio` (sin test). Algoritmo de D3: los mismos grupos para los dos modelos, remuestreados con el tamaño del test del protocolo; semillas de la GNN remuestreadas aparte; WL determinista. 10000 remuestreos. Puntos de F1 macro de algoritmo.

| Caso | Grupos por remuestreo | Diferencia fuera de bloque | Error típico | Anchura IC 95 % | Anchura IC 90 % | P(equivalencia) si Δ = 0 | P(equivalencia) si Δ = la de validación | Margen con 80 % si Δ = 0 |
|---|---|---|---|---|---|---|---|---|
| aleatorio_semillas_43_44 | 537 | -0.33 | 0.43 | 1.67 | 1.41 | 0.51 | 0.40 | ±1.25 |
| aleatorio_semillas_42_43_44 | 537 | -0.17 | 0.44 | 1.75 | 1.44 | 0.48 | 0.45 | ±1.28 |
| por_tamano_semillas_43_44 | 548 | -0.33 | 0.43 | 1.66 | 1.39 | 0.52 | 0.40 | ±1.25 |
| por_tamano_semillas_42_43_44 | 548 | -0.17 | 0.44 | 1.74 | 1.44 | 0.48 | 0.45 | ±1.28 |
