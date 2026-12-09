# Análisis posterior C: qué clases explican la diferencia de C1

> **Análisis posterior** (sec. 7 del pre-registro): no estaba en el plan, no tiene veredictos ni corrección de Holm y no sustituye ninguna cifra de `results/final/`. Los intervalos del 95 % (bootstrap de grupos y semillas, D3) son descriptivos.

Comparación C1 (`aleatorio`, GNN − WL): 2262 filas, 537 grupos, 20 clases.

La F1 macro es la media sobre las clases presentes, así que d̂ se reparte exactamente en una aportación por clase, (F1 GNN − F1 WL) / K. Suma de las aportaciones: **-0.63 puntos** (d̂ de C1 en `results/final/`: -0.63).

Clases ordenadas de la que más resta a la que más suma. F1 de la GNN: media ± desviación entre semillas. Última columna: desviación entre las 10 semillas de la aportación de la clase, en puntos de F1 macro (la de cada semilla, en `aportacion_por_semilla.csv`).

| Clase | Filas | F1 GNN | F1 WL | Aportación a d̂ (puntos) | IC 95 % | Desv. de la aportación entre semillas (puntos) |
|---|---|---|---|---|---|---|
| ae | 31 | 84.1 ± 1.8 | 93.1 | -0.45 | -1.44 a -0.00 | 0.09 |
| grover | 82 | 98.0 ± 0.8 | 100.0 | -0.10 | -0.27 a -0.00 | 0.04 |
| graphstate | 24 | 98.8 ± 1.7 | 100.0 | -0.06 | -0.28 a -0.00 | 0.08 |
| qaoa | 117 | 98.9 ± 0.4 | 100.0 | -0.06 | -0.14 a -0.01 | 0.02 |
| qftentangled | 34 | 99.3 ± 0.8 | 100.0 | -0.04 | -0.14 a -0.00 | 0.04 |
| ghz | 27 | 99.3 ± 1.3 | 100.0 | -0.04 | -0.18 a -0.00 | 0.06 |
| qnn | 240 | 99.5 ± 0.3 | 100.0 | -0.03 | -0.08 a -0.00 | 0.01 |
| cdkm_ripple_carry_adder | 28 | 99.5 ± 0.8 | 100.0 | -0.03 | -0.13 a -0.00 | 0.04 |
| bmw_quark_cardinality | 48 | 99.5 ± 0.9 | 100.0 | -0.03 | -0.13 a -0.00 | 0.04 |
| qft | 40 | 99.6 ± 0.6 | 100.0 | -0.02 | -0.10 a -0.00 | 0.03 |
| wstate | 30 | 99.7 ± 1.0 | 100.0 | -0.02 | -0.11 a -0.00 | 0.05 |
| bv | 360 | 99.7 ± 0.2 | 100.0 | -0.01 | -0.03 a -0.00 | 0.01 |
| vqe_real_amp | 150 | 100.0 ± 0.1 | 100.0 | -0.00 | -0.01 a -0.00 | 0.01 |
| vqe_two_local | 147 | 100.0 ± 0.0 | 100.0 | -0.00 | -0.00 a +0.00 | 0.00 |
| qpeinexact | 29 | 91.6 ± 4.2 | 91.5 | +0.00 | -0.30 a +0.39 | 0.21 |
| vqe_su2 | 240 | 99.9 ± 0.2 | 99.6 | +0.01 | -0.01 a +0.06 | 0.01 |
| simon | 192 | 99.4 ± 0.4 | 98.9 | +0.02 | -0.02 a +0.07 | 0.02 |
| dj | 375 | 99.7 ± 0.2 | 99.1 | +0.03 | -0.00 a +0.08 | 0.01 |
| qpeexact | 32 | 87.5 ± 4.2 | 86.7 | +0.04 | -0.33 a +0.57 | 0.21 |
| superdense_coding | 36 | 97.2 ± 1.6 | 94.7 | +0.12 | -0.06 a +0.51 | 0.08 |

Filas en desacuerdo (la GNN falla o acierta cuando al menos 6 de sus semillas lo hacen): la GNN falla y WL acierta en **7**; la GNN acierta y WL falla en **6**. Lista completa en `desacuerdos.csv`; la aportación de cada clase en cada semilla, en `aportacion_por_semilla.csv`.

Desacuerdos por modelo que acierta y clase real:

| acierta | algoritmo | filas |
|---|---|---|
| GNN | dj | 1 |
| GNN | qpeexact | 2 |
| GNN | simon | 3 |
| WL | ae | 4 |
| WL | bv | 1 |
| WL | qpeexact | 1 |
| WL | qpeinexact | 1 |
