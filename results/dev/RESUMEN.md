# Fase 16: puesta a punto en val de `abierto`

Pre-registro: `docs/PLAN_ANALISIS.md` (etiqueta `preregistro-v1`), secciones 5 y 6. Solo train y val de `abierto`: ningún desconocido ni nada del test.

- Variantes etiquetadas (F7) de val con clase: **533**; bien clasificadas por las 10 semillas: **529**.
- Gradientes integrados: 2 repeticiones con más pasos; **0 circuitos excluidos** (0.0 %).
- Con bloque característico: 318 variantes; sin la etiqueta del bloque (fuera de las métricas): {'bv': 3, 'cdkm_ripple_carry_adder': 2, 'dj': 11, 'grover': 1, 'simon': 2}.

## Comprobación de los detectores (enmienda 1)

Sin modelo, sobre las variantes etiquetadas de val: en qué fracción de las variantes de cada clase aparece cada patrón esperado (sec. 5.2). Un par por debajo del mínimo queda fuera de la comparación de patrones como «detector no válido para esta clase»; las contradicciones en la fuente se fijaron antes de la comprobación.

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
| ae | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| bmw_quark_cardinality | 6 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| bv | 115 | 97.4 | 100.0 | 0.0 | 0.0 | 0.0 |
| cdkm_ripple_carry_adder | 6 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| dj | 119 | 83.2 | 91.6 | 0.0 | 0.0 | 0.0 |
| ghz | 9 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| graphstate | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| grover | 26 | 23.1 | 100.0 | 0.0 | 0.0 | 96.2 |
| qaoa | 29 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qft | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qftentangled | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| qnn | 29 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| qpeexact | 6 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| qpeinexact | 6 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| simon | 60 | 3.3 | 100.0 | 0.0 | 0.0 | 0.0 |
| superdense_coding | 6 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| vqe_real_amp | 29 | 0.0 | 100.0 | 100.0 | 0.0 | 6.9 |
| vqe_su2 | 29 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| vqe_two_local | 29 | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| wstate | 6 | 0.0 | 100.0 | 100.0 | 0.0 | 0.0 |

## Bloque característico: todos los circuitos

| Importancia | AUROC macro (%) | IC 95 % | Precisión k macro (%) | IC 95 % |
|---|---|---|---|---|
| gradientes_integrados | 59.0 | 57.1–61.7 | 55.3 | 53.7–56.7 |
| gnnexplainer | 65.5 | 63.3–67.9 | 44.3 | 42.3–46.0 |
| oclusion | 70.0 | 66.2–73.1 | 67.0 | 62.9–70.3 |
| aleatoria | 50.0 | 50.0–50.0 | 31.8 | 30.3–33.3 |
| todas_cnot | 61.4 | 60.8–62.1 | 53.3 | 51.5–55.1 |
| instrucciones_multicubit | 49.3 | 48.7–49.7 | 31.9 | 30.3–33.4 |

## Bloque característico: solo bien clasificados

| Importancia | AUROC macro (%) | IC 95 % | Precisión k macro (%) | IC 95 % |
|---|---|---|---|---|
| gradientes_integrados | 59.1 | 57.2–61.8 | 55.5 | 53.9–56.8 |
| gnnexplainer | 65.6 | 63.2–67.9 | 44.4 | 42.5–46.1 |
| oclusion | 70.2 | 66.2–73.3 | 67.1 | 62.9–70.4 |
| aleatoria | 50.0 | 50.0–50.0 | 31.9 | 30.3–33.3 |
| todas_cnot | 61.4 | 60.7–62.0 | 53.2 | 51.4–55.0 |
| instrucciones_multicubit | 49.3 | 48.6–49.7 | 32.0 | 30.3–33.4 |

Desviación entre semillas (macro, todos los circuitos):

- gradientes_integrados (10 semillas): AUROC 55.5 ± 8.0; precisión 48.6 ± 5.0
- gnnexplainer (3 semillas): AUROC 56.5 ± 8.2; precisión 39.3 ± 6.4
- oclusion (10 semillas): AUROC 59.9 ± 7.1; precisión 51.7 ± 11.7

**Lectura (exploratoria, sec. 5.3):** una atribución «localiza el bloque característico» si el intervalo del 95 % de su AUROC macro queda por encima de las dos referencias (aleatoria y todas las CNOT).

- gradientes_integrados: no localiza el bloque (IC 95 % desde 57.1; aleatoria 50.0 (por encima), todas_cnot 61.4 (no por encima)).
- gnnexplainer: sí localiza el bloque (IC 95 % desde 63.3; aleatoria 50.0 (por encima), todas_cnot 61.4 (por encima)).
- oclusion: sí localiza el bloque (IC 95 % desde 66.2; aleatoria 50.0 (por encima), todas_cnot 61.4 (por encima)).

Observaciones para leer la tabla (no cambian el método):

- Si los gradientes integrados no quedan por encima de «todas las CNOT», no superan una referencia trivial que solo mira el tipo de puerta.
- La oclusión puntúa bloques F7 enteros (quita todas las puertas de una etiqueta) y el objetivo, el bloque característico, también es un bloque F7: todas sus puertas reciben el mismo valor. Su ventaja sobre los métodos que puntúan cada puerta se debe en parte a esa coincidencia de unidad.

## Motivos (todos)

- **ae**: [#1](motivos/todos_ae_1.svg) 5 circ. CE; [#2](motivos/todos_ae_2.svg) 5 circ. AE; [#3](motivos/todos_ae_3.svg) 5 circ. CE
- **bmw_quark_cardinality**: [#1](motivos/todos_bmw_quark_cardinality_1.svg) 6 circ. —; [#2](motivos/todos_bmw_quark_cardinality_2.svg) 5 circ. —; [#3](motivos/todos_bmw_quark_cardinality_3.svg) 4 circ. —
- **bv**: [#1](motivos/todos_bv_1.svg) 51 circ. CE; [#2](motivos/todos_bv_2.svg) 27 circ. —; [#3](motivos/todos_bv_3.svg) 22 circ. CE
- **cdkm_ripple_carry_adder**: [#1](motivos/todos_cdkm_ripple_carry_adder_1.svg) 3 circ. UNC; [#2](motivos/todos_cdkm_ripple_carry_adder_2.svg) 3 circ. UNC; [#3](motivos/todos_cdkm_ripple_carry_adder_3.svg) 2 circ. UNC
- **dj**: [#1](motivos/todos_dj_1.svg) 49 circ. —; [#2](motivos/todos_dj_2.svg) 14 circ. CE; [#3](motivos/todos_dj_3.svg) 13 circ. CE
- **ghz**: [#1](motivos/todos_ghz_1.svg) 4 circ. —; [#2](motivos/todos_ghz_2.svg) 2 circ. —
- **graphstate**: [#1](motivos/todos_graphstate_1.svg) 6 circ. CE; [#2](motivos/todos_graphstate_2.svg) 4 circ. —; [#3](motivos/todos_graphstate_3.svg) 4 circ. —
- **grover**: [#1](motivos/todos_grover_1.svg) 17 circ. UNC; [#2](motivos/todos_grover_2.svg) 17 circ. CE,UNC; [#3](motivos/todos_grover_3.svg) 17 circ. CE,UNC
- **qaoa**: [#1](motivos/todos_qaoa_1.svg) 16 circ. CE,US; [#2](motivos/todos_qaoa_2.svg) 14 circ. —; [#3](motivos/todos_qaoa_3.svg) 13 circ. —
- **qft**: [#1](motivos/todos_qft_1.svg) 6 circ. CE,US; [#2](motivos/todos_qft_2.svg) 6 circ. —; [#3](motivos/todos_qft_3.svg) 4 circ. CE,US
- **qftentangled**: [#1](motivos/todos_qftentangled_1.svg) 6 circ. —; [#2](motivos/todos_qftentangled_2.svg) 3 circ. —; [#3](motivos/todos_qftentangled_3.svg) 3 circ. —
- **qnn**: [#1](motivos/todos_qnn_1.svg) 12 circ. AE,CE; [#2](motivos/todos_qnn_2.svg) 9 circ. AE,CE; [#3](motivos/todos_qnn_3.svg) 9 circ. AE
- **qpeexact**: [#1](motivos/todos_qpeexact_1.svg) 4 circ. —; [#2](motivos/todos_qpeexact_2.svg) 2 circ. CE,QPE; [#3](motivos/todos_qpeexact_3.svg) 2 circ. CE,QPE
- **qpeinexact**: [#1](motivos/todos_qpeinexact_1.svg) 4 circ. QPE; [#2](motivos/todos_qpeinexact_2.svg) 4 circ. QPE; [#3](motivos/todos_qpeinexact_3.svg) 3 circ. CE,QPE
- **simon**: [#1](motivos/todos_simon_1.svg) 5 circ. —; [#2](motivos/todos_simon_2.svg) 4 circ. —; [#3](motivos/todos_simon_3.svg) 4 circ. —
- **superdense_coding**: [#1](motivos/todos_superdense_coding_1.svg) 4 circ. UNC; [#2](motivos/todos_superdense_coding_2.svg) 3 circ. UNC; [#3](motivos/todos_superdense_coding_3.svg) 1 circ. UNC
- **vqe_real_amp**: [#1](motivos/todos_vqe_real_amp_1.svg) 23 circ. AE; [#2](motivos/todos_vqe_real_amp_2.svg) 15 circ. AE,CE; [#3](motivos/todos_vqe_real_amp_3.svg) 12 circ. AE,CE
- **vqe_su2**: [#1](motivos/todos_vqe_su2_1.svg) 10 circ. AE; [#2](motivos/todos_vqe_su2_2.svg) 10 circ. AE; [#3](motivos/todos_vqe_su2_3.svg) 9 circ. AE
- **vqe_two_local**: [#1](motivos/todos_vqe_two_local_1.svg) 28 circ. AE; [#2](motivos/todos_vqe_two_local_2.svg) 21 circ. AE,CE; [#3](motivos/todos_vqe_two_local_3.svg) 18 circ. AE,CE
- **wstate**: [#1](motivos/todos_wstate_1.svg) 5 circ. AE,CE; [#2](motivos/todos_wstate_2.svg) 3 circ. AE,CE; [#3](motivos/todos_wstate_3.svg) 2 circ. CE

Patrones esperados en los 3 motivos más frecuentes, nivel principal:

- ae: esperados US, CE, QPE; en motivos CE; no esperados AE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos —; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

Patrones esperados en los 3 motivos más frecuentes, nivel secundario (incluye asignaciones propias):

- ae: esperados US, CE, QPE; en motivos CE; no esperados AE
- bv: esperados US; en motivos —; no esperados CE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos —; no esperados —
- qnn: esperados US, CE, AE; en motivos AE, CE; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- simon: esperados CE; en motivos —; no esperados —; excluidos (US: detector no válido para esta clase)
- superdense_coding: esperados CE; en motivos —; no esperados UNC
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

## Motivos (bien clasificados)

- **ae**: [#1](motivos/bien_clasificados_ae_1.svg) 5 circ. CE; [#2](motivos/bien_clasificados_ae_2.svg) 5 circ. AE; [#3](motivos/bien_clasificados_ae_3.svg) 5 circ. CE
- **bmw_quark_cardinality**: [#1](motivos/bien_clasificados_bmw_quark_cardinality_1.svg) 6 circ. —; [#2](motivos/bien_clasificados_bmw_quark_cardinality_2.svg) 5 circ. —; [#3](motivos/bien_clasificados_bmw_quark_cardinality_3.svg) 4 circ. —
- **bv**: [#1](motivos/bien_clasificados_bv_1.svg) 51 circ. CE; [#2](motivos/bien_clasificados_bv_2.svg) 27 circ. —; [#3](motivos/bien_clasificados_bv_3.svg) 22 circ. CE
- **cdkm_ripple_carry_adder**: [#1](motivos/bien_clasificados_cdkm_ripple_carry_adder_1.svg) 3 circ. UNC; [#2](motivos/bien_clasificados_cdkm_ripple_carry_adder_2.svg) 3 circ. UNC; [#3](motivos/bien_clasificados_cdkm_ripple_carry_adder_3.svg) 2 circ. UNC
- **dj**: [#1](motivos/bien_clasificados_dj_1.svg) 49 circ. —; [#2](motivos/bien_clasificados_dj_2.svg) 14 circ. CE; [#3](motivos/bien_clasificados_dj_3.svg) 13 circ. CE
- **ghz**: [#1](motivos/bien_clasificados_ghz_1.svg) 4 circ. —; [#2](motivos/bien_clasificados_ghz_2.svg) 2 circ. —
- **graphstate**: [#1](motivos/bien_clasificados_graphstate_1.svg) 6 circ. CE; [#2](motivos/bien_clasificados_graphstate_2.svg) 4 circ. —; [#3](motivos/bien_clasificados_graphstate_3.svg) 4 circ. —
- **grover**: [#1](motivos/bien_clasificados_grover_1.svg) 17 circ. UNC; [#2](motivos/bien_clasificados_grover_2.svg) 17 circ. CE,UNC; [#3](motivos/bien_clasificados_grover_3.svg) 17 circ. CE,UNC
- **qaoa**: [#1](motivos/bien_clasificados_qaoa_1.svg) 16 circ. CE,US; [#2](motivos/bien_clasificados_qaoa_2.svg) 14 circ. —; [#3](motivos/bien_clasificados_qaoa_3.svg) 13 circ. —
- **qft**: [#1](motivos/bien_clasificados_qft_1.svg) 6 circ. CE,US; [#2](motivos/bien_clasificados_qft_2.svg) 6 circ. —; [#3](motivos/bien_clasificados_qft_3.svg) 4 circ. CE,US
- **qftentangled**: [#1](motivos/bien_clasificados_qftentangled_1.svg) 6 circ. —; [#2](motivos/bien_clasificados_qftentangled_2.svg) 3 circ. —; [#3](motivos/bien_clasificados_qftentangled_3.svg) 3 circ. —
- **qnn**: [#1](motivos/bien_clasificados_qnn_1.svg) 12 circ. AE,CE; [#2](motivos/bien_clasificados_qnn_2.svg) 9 circ. AE,CE; [#3](motivos/bien_clasificados_qnn_3.svg) 9 circ. AE
- **qpeexact**: [#1](motivos/bien_clasificados_qpeexact_1.svg) 3 circ. —; [#2](motivos/bien_clasificados_qpeexact_2.svg) 2 circ. CE,QPE; [#3](motivos/bien_clasificados_qpeexact_3.svg) 2 circ. CE,QPE
- **qpeinexact**: [#1](motivos/bien_clasificados_qpeinexact_1.svg) 4 circ. QPE; [#2](motivos/bien_clasificados_qpeinexact_2.svg) 4 circ. QPE; [#3](motivos/bien_clasificados_qpeinexact_3.svg) 3 circ. CE,QPE
- **simon**: [#1](motivos/bien_clasificados_simon_1.svg) 5 circ. —; [#2](motivos/bien_clasificados_simon_2.svg) 4 circ. —; [#3](motivos/bien_clasificados_simon_3.svg) 4 circ. —
- **superdense_coding**: [#1](motivos/bien_clasificados_superdense_coding_1.svg) 4 circ. UNC; [#2](motivos/bien_clasificados_superdense_coding_2.svg) 3 circ. UNC; [#3](motivos/bien_clasificados_superdense_coding_3.svg) 1 circ. UNC
- **vqe_real_amp**: [#1](motivos/bien_clasificados_vqe_real_amp_1.svg) 23 circ. AE; [#2](motivos/bien_clasificados_vqe_real_amp_2.svg) 15 circ. AE,CE; [#3](motivos/bien_clasificados_vqe_real_amp_3.svg) 12 circ. AE,CE
- **vqe_su2**: [#1](motivos/bien_clasificados_vqe_su2_1.svg) 10 circ. AE; [#2](motivos/bien_clasificados_vqe_su2_2.svg) 10 circ. AE; [#3](motivos/bien_clasificados_vqe_su2_3.svg) 9 circ. AE
- **vqe_two_local**: [#1](motivos/bien_clasificados_vqe_two_local_1.svg) 28 circ. AE; [#2](motivos/bien_clasificados_vqe_two_local_2.svg) 21 circ. AE,CE; [#3](motivos/bien_clasificados_vqe_two_local_3.svg) 18 circ. AE,CE
- **wstate**: [#1](motivos/bien_clasificados_wstate_1.svg) 5 circ. AE,CE; [#2](motivos/bien_clasificados_wstate_2.svg) 3 circ. AE,CE; [#3](motivos/bien_clasificados_wstate_3.svg) 2 circ. CE

Patrones esperados en los 3 motivos más frecuentes, nivel principal:

- ae: esperados US, CE, QPE; en motivos CE; no esperados AE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos —; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

Patrones esperados en los 3 motivos más frecuentes, nivel secundario (incluye asignaciones propias):

- ae: esperados US, CE, QPE; en motivos CE; no esperados AE
- bv: esperados US; en motivos —; no esperados CE
- dj: esperados —; en motivos —; no esperados CE; excluidos (US: detector no válido para esta clase; UNC: detector no válido para esta clase)
- ghz: esperados CE; en motivos —; no esperados —; excluidos (US: contradicción en la fuente)
- graphstate: esperados US, CE; en motivos CE; no esperados —
- grover: esperados CE, UNC; en motivos CE, UNC; no esperados —; excluidos (US: detector no válido para esta clase)
- qaoa: esperados US, CE; en motivos CE, US; no esperados —
- qft: esperados US; en motivos US; no esperados CE
- qftentangled: esperados US, CE; en motivos —; no esperados —
- qnn: esperados US, CE, AE; en motivos AE, CE; no esperados —
- qpeexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- qpeinexact: esperados US, CE, QPE; en motivos CE, QPE; no esperados —
- simon: esperados CE; en motivos —; no esperados —; excluidos (US: detector no válido para esta clase)
- superdense_coding: esperados CE; en motivos —; no esperados UNC
- vqe_real_amp: esperados CE, AE; en motivos AE, CE; no esperados —
- vqe_su2: esperados AE; en motivos AE; no esperados —; excluidos (CE: detector no válido para esta clase)
- vqe_two_local: esperados CE, AE; en motivos AE, CE; no esperados —
- wstate: esperados CE; en motivos CE; no esperados AE

## Umbral de desconocidos

Acepta el 95.0 % de los 2190 conocidos de val con clase (sin variantes `solo_evaluacion` ni circuitos −1), por semilla.

| Puntuación | Umbral (media ± desviación, 10 semillas) |
|---|---|
| mahalanobis | 17.9247 ± 0.3048 |
| probabilidad_maxima | 0.9994 ± 0.0007 |
| energia | -15.0680 ± 1.3824 |
