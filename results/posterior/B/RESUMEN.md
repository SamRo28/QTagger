# Análisis posterior B: por_nivel por nivel de destino y por clase

> **Análisis posterior** (sec. 7 del pre-registro): no estaba en el plan, no tiene veredictos ni corrección de Holm y no sustituye ninguna cifra de `results/final/`. Los intervalos del 95 % (bootstrap de grupos y semillas, D3) son descriptivos.

Protocolo `por_nivel`: 457 filas de test (sin variantes `solo_evaluacion`), las mismas de `results/final/`. Cifras en %; la GNN, media ± desviación de sus 10 semillas.

**Niveles de cada conjunto** (filas sin variantes): el modelo se entrena y se valida en unos niveles y se evalúa en otros.

| conjunto | alg | indep | mapped | nativegates |
|---|---|---|---|---|
| test | 0 | 0 | 225 | 232 |
| train | 3653 | 985 | 0 | 0 |
| val | 1559 | 270 | 0 | 0 |

**F1 macro por nivel:**

| nivel | GNN | WL | F3 | E7 |
|---|---|---|---|---|
| mapped | 16.4 ± 2.1 | 27.5 ± — | 12.4 ± 0.7 | 4.5 ± 1.1 |
| nativegates | 29.0 ± 5.3 | 40.6 ± — | 26.8 ± 1.8 | 14.7 ± 0.8 |

**F1 por clase en `mapped`** (sensibilidad, en `por_clase_y_nivel.csv`):

| clase | soporte | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| ae | 6 | 2.0 ± 6.3 | 0.0 ± — | 0.0 ± 0.0 | 13.4 ± 0.1 |
| bmw_quark_cardinality | 6 | 17.7 ± 10.4 | 75.0 ± — | 0.0 ± 0.0 | 4.2 ± 0.0 |
| bv | 3 | 43.0 ± 15.7 | 40.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| cdkm_ripple_carry_adder | 2 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| dj | 9 | 2.7 ± 8.4 | 18.2 ± — | 0.0 ± 0.0 | 6.3 ± 0.3 |
| ghz | 9 | 5.0 ± 15.8 | 36.4 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| graphstate | 6 | 55.4 ± 9.5 | 66.7 ± — | 22.9 ± 12.0 | 2.0 ± 6.3 |
| grover | 2 | 4.9 ± 10.2 | 2.2 ± — | 0.0 ± 0.0 | 6.2 ± 0.1 |
| qaoa | 29 | 0.6 ± 1.8 | 6.7 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qft | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qftentangled | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qnn | 30 | 72.4 ± 23.2 | 98.4 ± — | 98.4 ± 0.0 | 38.2 ± 7.3 |
| qpeexact | 6 | 0.0 ± 0.0 | 15.4 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qpeinexact | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| simon | 3 | 0.0 ± 0.0 | 0.0 ± — | 65.8 ± 6.1 | 16.0 ± 20.7 |
| superdense_coding | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| vqe_real_amp | 30 | 58.9 ± 26.5 | 60.0 ± — | 12.6 ± 0.1 | 0.0 ± 0.0 |
| vqe_su2 | 30 | 55.8 ± 10.6 | 98.3 ± — | 48.0 ± 0.6 | 3.1 ± 3.3 |
| vqe_two_local | 24 | 9.1 ± 13.6 | 32.4 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| wstate | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |

Confusiones más frecuentes de GNN en `mapped` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qaoa | grover | 11.1 |
| qaoa | bmw_quark_cardinality | 10.3 |
| qnn | bmw_quark_cardinality | 9.3 |
| vqe_two_local | vqe_su2 | 8.0 |
| ghz | graphstate | 7.8 |
| vqe_su2 | bmw_quark_cardinality | 7.5 |
| vqe_real_amp | vqe_su2 | 6.7 |
| vqe_two_local | grover | 5.7 |
| vqe_two_local | vqe_real_amp | 5.5 |
| qaoa | vqe_real_amp | 3.6 |

Confusiones más frecuentes de WL en `mapped` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qaoa | grover | 21.0 |
| vqe_two_local | grover | 17.0 |
| vqe_real_amp | grover | 10.0 |
| dj | grover | 7.0 |
| qft | grover | 6.0 |
| wstate | grover | 5.0 |
| ae | grover | 5.0 |
| qftentangled | grover | 5.0 |
| vqe_real_amp | vqe_two_local | 5.0 |
| qaoa | bmw_quark_cardinality | 4.0 |

Confusiones más frecuentes de F3 en `mapped` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| vqe_real_amp | vqe_su2 | 27.0 |
| qaoa | grover | 19.0 |
| vqe_two_local | wstate | 10.9 |
| ghz | vqe_real_amp | 9.0 |
| qaoa | bmw_quark_cardinality | 7.5 |
| vqe_two_local | bmw_quark_cardinality | 7.4 |
| wstate | vqe_su2 | 6.0 |
| dj | wstate | 6.0 |
| qpeinexact | vqe_su2 | 5.0 |
| qft | vqe_su2 | 4.9 |

Confusiones más frecuentes de E7 en `mapped` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qaoa | ae | 20.4 |
| vqe_su2 | bmw_quark_cardinality | 20.0 |
| vqe_real_amp | bmw_quark_cardinality | 19.9 |
| vqe_two_local | grover | 14.6 |
| qnn | dj | 14.2 |
| qaoa | grover | 8.6 |
| vqe_two_local | ae | 8.4 |
| dj | wstate | 8.0 |
| vqe_su2 | vqe_two_local | 8.0 |
| vqe_real_amp | vqe_two_local | 7.5 |

**F1 por clase en `nativegates`** (sensibilidad, en `por_clase_y_nivel.csv`):

| clase | soporte | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|
| ae | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 25.6 ± 1.6 |
| bmw_quark_cardinality | 6 | 22.7 ± 11.5 | 0.0 ± — | 0.0 ± 0.0 | 3.2 ± 0.0 |
| bv | 6 | 97.1 ± 6.0 | 100.0 ± — | 76.9 ± 0.0 | 78.9 ± 5.4 |
| cdkm_ripple_carry_adder | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 69.1 ± 7.7 |
| dj | 9 | 85.0 ± 8.5 | 94.7 ± — | 87.6 ± 4.8 | 26.5 ± 3.6 |
| ghz | 9 | 5.0 ± 15.8 | 71.4 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| grover | 2 | 14.8 ± 21.5 | 16.7 ± — | 0.0 ± 0.0 | 40.0 ± 0.0 |
| qaoa | 30 | 18.1 ± 22.7 | 33.3 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qft | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qftentangled | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qnn | 30 | 90.3 ± 8.8 | 98.4 ± — | 100.0 ± 0.0 | 28.8 ± 5.7 |
| qpeexact | 6 | 7.8 ± 19.2 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| qpeinexact | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| simon | 2 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| superdense_coding | 6 | 9.9 ± 23.1 | 75.0 ± — | 74.0 ± 12.6 | 0.0 ± 0.0 |
| vqe_real_amp | 30 | 47.3 ± 29.1 | 93.1 ± — | 31.2 ± 2.6 | 0.0 ± 0.0 |
| vqe_su2 | 30 | 69.7 ± 19.6 | 93.5 ± — | 63.3 ± 1.4 | 6.4 ± 4.2 |
| vqe_two_local | 30 | 74.8 ± 13.5 | 65.9 ± — | 47.2 ± 0.3 | 0.0 ± 0.0 |
| wstate | 6 | 9.2 ± 16.6 | 28.6 ± — | 29.5 ± 26.8 | 0.0 ± 0.0 |

Confusiones más frecuentes de GNN en `nativegates` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qaoa | bmw_quark_cardinality | 21.0 |
| vqe_real_amp | vqe_su2 | 12.1 |
| ghz | graphstate | 4.8 |
| wstate | vqe_real_amp | 3.4 |
| qaoa | grover | 3.3 |
| superdense_coding | qaoa | 3.2 |
| qft | vqe_su2 | 3.1 |
| ae | bmw_quark_cardinality | 3.0 |
| qpeexact | bmw_quark_cardinality | 3.0 |
| vqe_two_local | bmw_quark_cardinality | 2.8 |

Confusiones más frecuentes de WL en `nativegates` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qaoa | vqe_two_local | 24.0 |
| qft | wstate | 6.0 |
| ae | wstate | 6.0 |
| cdkm_ripple_carry_adder | grover | 6.0 |
| qftentangled | wstate | 6.0 |
| qpeinexact | wstate | 5.0 |
| qpeexact | wstate | 4.0 |
| ghz | superdense_coding | 4.0 |
| bmw_quark_cardinality | wstate | 3.0 |
| vqe_real_amp | vqe_two_local | 3.0 |

Confusiones más frecuentes de F3 en `nativegates` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| vqe_real_amp | vqe_su2 | 20.7 |
| qaoa | vqe_two_local | 18.2 |
| ghz | vqe_real_amp | 9.0 |
| qftentangled | vqe_two_local | 6.0 |
| qft | vqe_two_local | 6.0 |
| bmw_quark_cardinality | vqe_su2 | 6.0 |
| qpeexact | vqe_two_local | 5.7 |
| cdkm_ripple_carry_adder | vqe_real_amp | 5.2 |
| ae | vqe_two_local | 5.0 |
| qpeinexact | vqe_two_local | 5.0 |

Confusiones más frecuentes de E7 en `nativegates` (filas, media de semillas):

| real | predicha | filas |
|---|---|---|
| qnn | dj | 17.9 |
| vqe_su2 | bmw_quark_cardinality | 17.0 |
| vqe_real_amp | bmw_quark_cardinality | 15.3 |
| vqe_two_local | qftentangled | 13.8 |
| vqe_su2 | vqe_two_local | 11.7 |
| vqe_two_local | bmw_quark_cardinality | 9.5 |
| vqe_real_amp | vqe_two_local | 9.3 |
| qaoa | qpeinexact | 9.0 |
| qaoa | ae | 9.0 |
| qaoa | bmw_quark_cardinality | 8.1 |

**Exactitud de algoritmo por nivel y familia de la clase real:**

| nivel | familia | filas | GNN | WL | F3 | E7 |
|---|---|---|---|---|---|---|
| mapped | aritmetica | 2 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| mapped | oraculos | 17 | 10.0 ± 6.8 | 17.6 ± — | 17.1 ± 1.9 | 14.1 ± 3.0 |
| mapped | preparacion_estados | 21 | 26.7 ± 6.8 | 38.1 ± — | 3.8 ± 2.0 | 0.5 ± 1.5 |
| mapped | protocolos | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 0.0 ± 0.0 |
| mapped | qft_fase | 30 | 0.3 ± 1.1 | 3.3 ± — | 0.0 ± 0.0 | 13.3 ± 0.0 |
| mapped | variacionales | 149 | 45.1 ± 8.9 | 58.4 ± — | 41.0 ± 0.2 | 7.2 ± 1.7 |
| nativegates | aritmetica | 6 | 0.0 ± 0.0 | 0.0 ± — | 0.0 ± 0.0 | 53.3 ± 10.5 |
| nativegates | oraculos | 19 | 81.6 ± 2.8 | 84.2 ± — | 73.7 ± 0.0 | 56.8 ± 5.4 |
| nativegates | preparacion_estados | 15 | 6.7 ± 11.3 | 73.3 ± — | 12.0 ± 12.5 | 0.0 ± 0.0 |
| nativegates | protocolos | 6 | 11.7 ± 31.5 | 100.0 ± — | 60.0 ± 14.1 | 0.0 ± 0.0 |
| nativegates | qft_fase | 30 | 1.3 ± 3.2 | 0.0 ± — | 0.0 ± 0.0 | 16.7 ± 0.0 |
| nativegates | variacionales | 156 | 66.5 ± 14.6 | 77.6 ± — | 59.2 ± 0.5 | 5.3 ± 1.0 |
