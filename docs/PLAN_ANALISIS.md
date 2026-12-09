# Plan de análisis (pre-registro)

> **Versión aprobada el 7-12-2026, con la etiqueta `preregistro-v1`.** Desde la etiqueta, este
> archivo no se cambia. Cualquier cambio posterior va en una sección «Enmiendas» con fecha y
> motivo, y siempre antes de la fase 17.

Este documento fija, **antes de abrir el test**, qué se evalúa, cómo se compara y cómo se lee
cada resultado. Todo lo de aquí se ejecuta una sola vez con `qcclass evaluar-final`
(fase 17). Antes de la fase 17 no se evalúa nada en test ni en los desconocidos.

**Bases comunes:**

- **Dataset:** `dataset-v1.1` (`data/VERSION.json`). `evaluar-final` aborta si la versión o la
  huella no coinciden.
- **Unidad de evaluación:** el circuito.
- **Incertidumbre:** bootstrap por grupos. Se remuestrea el circuito base (`group_id`) con todas
  sus variantes.
- **Reglas de filas** (`evaluacion/predicciones.py`):
  - las etiquetas −2 (desconocido) nunca cuentan entre los conocidos;
  - las −1 (solo familia) cuentan solo en la cabeza de familia;
  - las variantes `solo_evaluacion` (F7 etiquetadas) quedan fuera de las métricas principales.
- **Bootstrap:** 10 000 remuestreos (`configs/evaluacion.yaml`). Cada comparación usa su propia
  semilla, `derive_seed(42, "final", <id de la comparación>)`, con la semilla 42 de ese mismo
  archivo.
- **Cálculos previos:** `scripts/preregistro_calculos.py` los rehace y los escribe en
  `results/preregistro/`. Solo usa predicciones fuera de bloque de la validación, el train y el
  número de grupos de cada test; nunca el test ni los desconocidos.

---

## 1. Finalistas que irán a test

Los finalistas son el mejor clasificador de cada peldaño de la línea base, elegido por la F1
macro de algoritmo en la validación cruzada (fase 10), y la GNN.

| Peldaño | Modelo | Configuración | Origen |
|---|---|---|---|
| E7 (solo tamaño) | `random_forest` | `{"n_estimators": 200, "max_depth": null, "max_features": 1.0, "min_samples_leaf": 1}` | `results/baseline/RESUMEN.md` |
| F3 (recuentos y grafo) | `random_forest` | `{"n_estimators": 300, "max_depth": 16, "max_features": 0.5, "min_samples_leaf": 1}` | ídem |
| WL | `hist_gradient_boosting` | `{"min_samples_leaf": 50, "max_leaf_nodes": 32, "h": 3, "columnas_wl": 2048, "learning_rate": 0.0970…, "max_iter": 150, "l2_regularization": 0.0107…, "min_circuitos": 5}`, con todos los decimales en el RESUMEN | ídem (estudio `…wl.hist_gradient_boosting.algoritmo.r2`) |
| GNN | intento 19 | GINE 128×5, sin nodo virtual, media + máximo, 100 épocas, tasa de aprendizaje 7,2e-4, dropout 0,05, λ 0,36, regularización 1,5e-3 (`configs/experimentos/gnn_mejor.yaml`) | `results/busqueda_gnn/gnn_aleatorio_v1/RESUMEN.md` |

- **No hay red convolucional 1D:** no se hizo en la fase 13. Tampoco van a test los demás
  clasificadores de cada peldaño.
- **Hiperparámetros:** se eligieron en la validación cruzada de `aleatorio` y se reutilizan sin
  cambios en todos los protocolos.
- **La configuración de la GNN no cambia por las ablaciones.** La sensibilidad de la fase 13 no
  fue concluyente para JK ni para la cabeza de familia, y cambiarla sería ajustar el modelo con
  esas mismas ablaciones.

**Semillas:**

- **GNN:** 10 semillas nuevas, de la 100 a la 109. Ninguna ejecución de la búsqueda ni de las
  ablaciones se reutiliza.
- **E7 y F3:** 10 semillas (100–109), porque Random Forest tiene aleatoriedad.
- **WL:** HistGradientBoosting con `early_stopping=False` y sin submuestreo es determinista. En
  la fase 15 se comprueba que sus 10 semillas dan predicciones idénticas. Si es así, WL es un
  solo modelo **sin dimensión de semillas**. Si no lo es, se para y se pregunta.

| Protocolo | Finalistas | Entrenamiento |
|---|---|---|
| `aleatorio` | los cuatro | train + val |
| `por_tamano` | los cuatro | train + val |
| `oraculos_no_vistos` | los cuatro | train + val |
| `por_nivel` | los cuatro | train + val |
| `abierto` | GNN | **solo train**: val sirve para el umbral de desconocidos y para la fase 16 |

---

## 2. Comparaciones

### 2.1 Algoritmo del bootstrap pareado (D3)

Se usa para todas las comparaciones entre dos modelos A y B evaluados en las mismas filas de
test.

**Entradas:**

- las filas que cuentan, con sus grupos. Hay *n* grupos distintos;
- de A, las predicciones de sus semillas, S_A = 10 (o 1 si es determinista);
- de B, las de las suyas, S_B = 10 (o 1);
- la métrica *M* (por defecto, F1 macro de algoritmo) y *B* = 10 000 remuestreos.

**Cálculo previo:** la matriz de confusión de cada grupo con cada semilla de cada modelo.

**Para cada réplica b = 1…B:**

1. **Grupos.** Se sortean *n* grupos con reemplazo: un vector de recuentos w_b, con distribución
   multinomial(*n*, 1/*n*). **El mismo w_b se aplica a los dos modelos**, porque los circuitos sí
   están emparejados.
2. **Semillas de A.** Se sortean S_A semillas de A con reemplazo, de forma independiente de todo
   lo demás. Un modelo determinista no tiene este paso: siempre se usa su única predicción.
3. **Semillas de B.** Ídem para B, con un sorteo independiente del de A. Las semillas de A y de B
   **no están emparejadas**: que las dos tengan una semilla «100» no las relaciona.
4. **Métrica por semilla.** Para cada semilla sorteada, la matriz de confusión de la réplica es
   la suma de las de sus grupos ponderada por w_b, y de ella sale *M*.
5. **Diferencia.** M̄_A,b = media de *M* sobre las semillas sorteadas de A; M̄_B,b, ídem para B.
   La diferencia de la réplica es d_b = M̄_A,b − M̄_B,b.

**Resultados:**

- **Estimación puntual:** d̂ = (media de *M* sobre las S_A semillas de A en el test completo) −
  (ídem para B). Sin remuestrear.
- **Intervalo del 95 %:** percentiles 2,5 y 97,5 de {d_b}. **Intervalo del 90 %:** percentiles 5 y
  95.
- **Valor p bilateral:**
  - p = mín(1, 2·mín(p⁻, p⁺)), con p⁻ = (1 + #{d_b ≤ 0}) / (B + 1) y
    p⁺ = (1 + #{d_b ≥ 0}) / (B + 1);
  - es la proporción de réplicas al otro lado del 0, contada en las dos colas;
  - sumar 1 evita un p = 0 imposible: con 10 000 réplicas, el menor p posible es ≈ 2·10⁻⁴;
  - el p que calcula hoy `paired_bootstrap` no suma ese 1: `evaluar-final` lo añade.
- **Ajuste de Holm, solo en las tres comparaciones principales:**
  - se ordenan sus valores p de menor a mayor: p₍₁₎ ≤ p₍₂₎ ≤ p₍₃₎;
  - p̃₍ᵢ₎ = máx_{j ≤ i} mín(1, (3 − j + 1)·p₍ⱼ₎), como `bootstrap.holm`;
  - **una comparación es significativa si p̃ < 0,05.**
- **Qué se informa:** los intervalos se informan **sin ajustar**, junto a la decisión ajustada por
  Holm: d̂, el intervalo del 95 % sin ajustar, p y p̃.

**Por qué así:**

- Al remuestrear las semillas en el mismo bootstrap, el intervalo ya incluye las dos fuentes de
  incertidumbre: la de los datos (los grupos) y la del entrenamiento (las semillas).
- Es la lección de la fase 13: no queda un σ aparte con el que dividir, que podría cambiar la
  lectura según cómo se estime.
- **El conjunto que promedia las probabilidades de las semillas es exploratorio.**

### 2.2 Comparaciones principales (familia de Holm)

| Id | Comparación | Hipótesis | Por qué esa dirección |
|---|---|---|---|
| C1 | GNN − WL, `aleatorio` | GNN > WL | La GNN ve el orden y los ángulos de las puertas como valores continuos. WL solo ve vecindarios de 3 pasos, con los ángulos de `rz` en una rejilla de π/16 |
| C2 | GNN − WL, `por_tamano` | GNN > WL | El paso de mensajes aplica la misma regla local a cualquier tamaño, mientras que los circuitos más grandes que los de train pueden tener huellas WL que nunca se vieron |
| C3 | GNN − E7, `aleatorio` | GNN > E7 | Comprobación de que la red aprende algo más que el tamaño del circuito |

**Métrica:** F1 macro de algoritmo en el test del protocolo.

**Contexto de validación** (no cambia las hipótesis, que vienen del plan):
- fuera de bloque, la GNN con sus semillas nuevas (43 y 44) queda **0,33 puntos por debajo** de
  WL (`results/preregistro/anchura_equivalencia.md`);
- el +0,15 de la fase 12 era el intento 19, el ganador de la búsqueda;
- **C1 puede no confirmarse**, y por eso hay una categoría de equivalencia (2.3).

### 2.3 Veredictos (fijados de antemano)

Cada comparación da **dos veredictos independientes**, que se calculan con el mismo bootstrap
(2.1).

**1. Veredicto estadístico:** ¿hay una diferencia distinguible del azar?

| Condición | Veredicto |
|---|---|
| p̃ < 0,05 y d̂ > 0 | «superior» |
| p̃ < 0,05 y d̂ < 0 | «inferior» |
| p̃ ≥ 0,05 | «sin diferencia significativa» |

En C1–C3, p̃ es el valor p bilateral de 2.1 ajustado por Holm sobre las tres.

**2. Veredicto práctico:** ¿la diferencia es tan pequeña que da igual?

| Condición | Veredicto |
|---|---|
| El intervalo del 90 % de d cae entero dentro de [−1, +1] puntos | «equivalente» |
| Si no | «no equivalente» |

- Equivale a una prueba TOST con α = 0,05 en cada lado (D6).
- No lleva Holm: responde a otra pregunta, no a la de superioridad, y no cambia el veredicto
  estadístico.

**Frase final.** Combina los dos veredictos. Las seis combinaciones se fijan aquí:

| Estadístico | Práctico | Frase final | Qué quiere decir |
|---|---|---|---|
| superior | no equivalente | **«superior»** | Mejor, y por más de lo que se considera igual (o sin poder descartarlo) |
| superior | equivalente | **«superior, pero equivalente en la práctica»** | Mejor de forma detectable, pero por menos de 1 punto |
| inferior | no equivalente | **«inferior»** | Peor, y por más de lo que se considera igual (o sin poder descartarlo) |
| inferior | equivalente | **«inferior, pero equivalente en la práctica»** | Peor de forma detectable, pero por menos de 1 punto |
| sin diferencia significativa | equivalente | **«equivalente»** | No se distinguen, y la diferencia queda acotada dentro de ±1 punto |
| sin diferencia significativa | no equivalente | **«no concluyente»** | Ni se distinguen ni se puede acotar la diferencia: el test no basta para decidir |

**Cómo se aplica:**

- **Hipótesis principales (GNN > rival):** se confirman solo si el veredicto estadístico es
  «superior». Con «inferior», la hipótesis se rechaza en la dirección contraria. Con «sin
  diferencia significativa», no se confirma.
- **Lo que siempre se informa:**
  - las dos frases;
  - d̂;
  - el intervalo del 95 % sin ajustar;
  - el intervalo del 90 %;
  - p y p̃.
- **Las tres comparaciones principales llevan los dos veredictos**, también C3 (GNN frente a
  E7). En C3 no se espera la equivalencia, porque la diferencia de validación es de decenas de
  puntos, pero aplicar la misma regla a todas evita tratar una de forma distinta.

### 2.4 Hipótesis secundarias (fuera de la familia de Holm)

Las tres tienen la misma dirección, **GNN > WL**, y el mismo algoritmo 2.1. Se informan con d̂,
el intervalo del 95 % sin ajustar y los dos veredictos de 2.3. La diferencia con las
principales es el veredicto estadístico: usa el valor p **sin ajustar** (p < 0,05), que equivale
a que el intervalo del 95 % excluya el 0. Se declaran **secundarias** en cada tabla.

| Id | Dónde | Métrica | Por qué se espera GNN > WL |
|---|---|---|---|
| S-a | Protocolo `por_nivel` (train ALG + INDEP, test NATIVEGATES + MAPPED) | F1 macro de algoritmo | La compilación cambia las puertas y alarga el circuito. Los recuentos de vecindarios exactos de WL cambian con ella, y la GNN puede aprender patrones más robustos |
| S-b | Test de `aleatorio`, solo las filas de nivel `mapped` | F1 macro de algoritmo, sobre las clases presentes en esas filas | El enrutado inserta SWAP y alarga las cadenas de dependencias: los vecindarios de profundidad 3 de WL se diluyen |
| S-c | Test de `aleatorio`, las 12 clases de la regla de abajo | F1 macro de algoritmo restringida a esas 12 clases: media de su F1 por clase, calculada con la matriz de confusión de **todas** las filas | WL etiqueta los ángulos de `rz` en una rejilla de π/16 y manda el resto a «otro». La GNN los ve como seno y coseno. Donde la clase depende de ángulos fuera de la rejilla, WL pierde información |

**Regla de las clases de S-c, fijada sobre los datos de train:**

- **Datos:** los circuitos de train de `aleatorio` (todos los niveles, sin variantes
  `solo_evaluacion`, solo los que tienen clase de algoritmo).
- **Criterio por circuito:** se marca si tiene al menos un ángulo que no es múltiplo de π/16. La
  tolerancia es de 10⁻³ rad, porque los tokens F6 guardan los ángulos con 3 decimales.
- **Criterio por clase:** entra si al menos el **50 %** de sus circuitos de train están marcados.
- **Resultado** (`results/preregistro/clases_angulos.csv`):

| Clase | Circuitos de train | Proporción con ángulos fuera de la rejilla | ¿Entra? |
|---|---|---|---|
| `ae`, `bmw_quark_cardinality`, `qaoa`, `qnn`, `vqe_real_amp`, `vqe_su2`, `vqe_two_local` | 125–816 | 100 % | sí |
| `qpeexact` | 145 | 97,9 % | sí |
| `qpeinexact` | 143 | 97,2 % | sí |
| `wstate` | 135 | 96,3 % | sí |
| `qftentangled` | 164 | 94,5 % | sí |
| `qft` | 158 | 93,7 % | sí |
| `graphstate` | 104 | 19,2 % | no |
| `grover` | 313 | 17,3 % | no |
| `cdkm_ripple_carry_adder` | 118 | 9,3 % | no |
| `superdense_coding` | 162 | 3,7 % | no |
| `bv`, `dj`, `simon`, `ghz` | 122–321 | 0–0,6 % | no |

La separación es nítida: entre el 19 % y el 94 % no hay ninguna clase, así que la lista no
depende del umbral elegido dentro de ese intervalo.

Las demás comparaciones en test son **exploratorias**: sin Holm, con su intervalo del 95 % y
con «exploratoria» en cada tabla. Entre ellas:
- GNN frente a F3;
- la GNN frente a WL en `oraculos_no_vistos`;
- la cabeza de familia;
- cualquier desglose que no sea S-b.

---

## 3. Métricas y desgloses

Se calculan por protocolo, por finalista y por cabeza (algoritmo y familia), con
`evaluacion/informe.py`:

- **Principal:** F1 macro.
- **Secundarias:** exactitud balanceada, exactitud, top-3 (con probabilidades), MCC, F1 por
  clase y matriz de confusión.
- **Intervalos:** bootstrap por grupos al 95 %.
- **Desgloses:**
  - por nivel (`alg`, `indep`, `nativegates`, `mapped`);
  - por tamaño lógico;
  - por familia;
  - `grover` por `construccion_mcx` y `dj` por `tipo_oraculo_dj`. Son obligatorios: detectan si
    el modelo se apoya en la construcción o en la linealidad del oráculo.

Particularidades:

- **`oraculos_no_vistos`:** solo la familia de oráculos (`dj`, `bv`, `simon`, `grover`). La
  cabeza de familia no se informa, porque solo hay una familia.
- **`por_nivel`:** el desglose por nivel es la lectura principal del protocolo.
- **`abierto`:** las mismas métricas sobre los conocidos de test, para comprobar que coinciden
  con `aleatorio`, y además todo lo de la sección 6.
- **Variantes `solo_evaluacion`:** sus métricas van aparte, en una tabla exploratoria.

---

## 4. Ruido de entrenamiento: con qué σ se lee cada cosa

**Lección de la fase 13:** la lectura de una ablación cambió de «ruido» a «efecto» al cambiar el
σ con el que se dividía. Era 0,36 con la semilla 42 del completo y 0,19 sin ella, con solo 5
grados de libertad.

Por eso aquí se fija **de antemano** qué σ se usa en cada sitio, de dónde sale y cuántos grados
de libertad tiene. **Ninguna cifra elegida como «la mejor» entra en un σ ni en una comparación.**

| Dónde | σ que se usa | Grados de libertad | Para qué |
|---|---|---|---|
| Cifra de cada modelo con aleatoriedad (protocolo × métrica) | Desviación típica (n − 1) de la métrica entre sus 10 semillas, en el test completo | 9 | Se informa siempre como «media ± desviación (10 semillas)» |
| Comparaciones (principales, secundarias y exploratorias) | **Ninguna σ aparte.** El ruido de semillas entra en el bootstrap (2.1) | — | El intervalo y el valor p ya incluyen datos y entrenamiento |
| Ruido de la GNN, como contexto en el informe | σ combinada de la GNN: media de las varianzas entre semillas de los 5 protocolos | 45 | Contexto. No decide ninguna comparación |
| Fase 16 (val de `abierto`) | Desviación entre las 10 semillas de cada medida | 9 | Se informa junto a cada cifra; no hay reglas de umbral sobre ella |

**Reglas fijas:**

- No se estima un σ con menos de 9 grados de libertad para leer un resultado. Si alguna vez
  hiciera falta, la lectura es exploratoria y lo dice.
- Un σ se fija antes de calcular la diferencia que va a leer, y no se cambia por otro después
  de verla. Si se quiere probar otro σ, va como sensibilidad exploratoria y la lectura oficial
  no cambia.
- Las cifras de validación de las fases 10–13 se citan solo como contexto, nunca como el σ del
  test: σ de 0,36 y de 0,29, y ruido de GPU de 0,28.

---

## 5. Explicabilidad

Se aplica a los modelos finales de `aleatorio` (10 semillas), sobre las **556 variantes
etiquetadas (F7) de test**, en la fase 17. La puesta a punto se hace en la fase 16, sobre val de
`abierto`.

Todas las métricas de esta sección se informan **dos veces**:

1. **Sobre todos los circuitos.**
2. **Solo sobre los bien clasificados:** los circuitos en los que **las 10 semillas** predicen la
   clase real. Se informa cuántos son por clase.

**Por qué dos veces:** en un error, la atribución a la clase real explica por qué el modelo *no*
la eligió, que es otra pregunta. Separarlo evita mezclar las dos lecturas. Se pide la
unanimidad de las 10 semillas porque la importancia se promedia sobre las 10, y así todas
explican una decisión acertada.

### 5.1 Bloque característico de cada algoritmo

El bloque característico es la parte del circuito que distingue a un algoritmo de los de su
familia: el bloque de F7 que se espera que pese más en la atribución.

Solo lo tienen las clases cuyo F7 marca subrutinas. En las demás, las etiquetas de F7 son
puertas sueltas (`h`, `cx`, `ry`…): no tienen bloque característico y quedan fuera de las
métricas por bloque.

| Clase | Bloque característico (etiqueta F7) | Por qué | Variantes en test |
|---|---|---|---|
| `grover` | `difusor` | El oráculo marca un estado, como en otros algoritmos de oráculo. El difusor (amplificación) es lo propio de Grover | 26 |
| `dj` | `oraculo` | Los Hadamard iniciales y finales son los mismos que en BV; la diferencia está en el oráculo (constante o equilibrado) | 119 |
| `bv` | `oraculo` | Ídem: oráculo de producto escalar | 115 |
| `simon` | `oraculo` | Las copias con CX del oráculo de Simon. Las capas de Hadamard son comunes a la familia | 61 |
| `ae` | `c-unitary` | La `qft_dg` es común con QPE. Lo propio de AE son las potencias controladas del operador de Grover | 6 |
| `qftentangled` | puertas fuera de `qft` (preparación con `h` y `cx`) | La `qft` es idéntica a la de la clase `qft`; la diferencia es el estado entrelazado previo | 6 |
| `cdkm_ripple_carry_adder` | `MAJ` y `UMA` | Las celdas mayoría/desmayoría definen el sumador de Cuccaro | 4 |

**Quedan fuera** (su F7 no marca subrutinas):
- `qft`: un único bloque, el circuito entero;
- `qpeexact` y `qpeinexact`: la QFT inversa está aplanada en `cp`, `h` y `swap`, y lo que las
  distingue es el ángulo;
- `ghz`, `wstate`, `graphstate`, `superdense_coding`, `qaoa`, `vqe_*`, `qnn` y
  `bmw_quark_cardinality`;
- las clases solo de familia (−1).

**En total, 337 de las 556 variantes, de 7 clases.**

### 5.2 Patrones esperados (cotejados con Shen et al.)

**Fuente:** J. Shen, J. Ammermann, C. König e I. Schaefer, *Quantum Pattern Detection: Accurate
State- and Circuit-based Analyses*, arXiv:2501.15895 (Q-SE 2025). Las páginas son las del
preprint de arXiv.

**Los patrones** son los ocho que detecta su marco (sección II.B, pp. 2–3; Tab. I, p. 3), tomados
de Leymann et al. y Weigold et al.:

| Sigla | Patrón | Definición en Shen et al. |
|---|---|---|
| US | Superposición uniforme (*Uniform Superposition*) | Hadamard sobre cada cúbit (p. 3) |
| CE | Crear entrelazamiento (*Creating Entanglement*) | Paso de un estado no entrelazado a uno entrelazado (p. 2); ejemplo con H seguida de CNOT, Fig. 1 (p. 2) |
| BE | Codificación en base (*Basis Encoding*) | Bits clásicos codificados con puertas X (p. 3) |
| AE | Codificación en ángulos (*Angle Encoding*) | Datos clásicos como ángulo de `Ry` (p. 3) |
| AMP | Codificación en amplitudes (*Amplitude Encoding*) | Datos en las amplitudes (p. 3) |
| QPE | Estimación de fase (*Quantum Phase Estimation*) | Estimar el valor propio de un unitario (p. 3) |
| UNC | Descomputar (*Uncompute*) | Deshacer entrelazamientos no deseados con U_f⁻¹ (Fig. 2, p. 3); se detecta buscando un subcircuito seguido de su inverso (Alg. 2, p. 4) |
| PSM | Medición post-selectiva | **Excluido:** las medidas finales se eliminan al normalizar |

**Lo que cambia respecto al borrador.** Shen et al. no tienen los patrones Oráculo,
Amplificación de amplitud, Transformada de Fourier ni Ansatz variacional, así que salen de la
tabla.
- El Oráculo es un patrón de Leymann, pero en el artículo solo aparece como uno de los que
  detecta Pérez-Castillo et al. (p. 5).
- Las asignaciones salen ahora de su **Tab. II (p. 5)**, la verdad de referencia de su
  evaluación.

**Tabla por clase:**

| Clase | Patrones esperados | Respaldo | Estado |
|---|---|---|---|
| `dj` | US, UNC | Tab. II, fila «Deutsch-Jozsa» (p. 5) | Respaldada (principal) |
| `grover` | US, CE, UNC | Tab. II, fila «Grover» (p. 5) | Respaldada (principal) |
| `ae` | US, CE, QPE | Tab. II, fila «Amplitude Estimation» (p. 5) | Respaldada (principal) |
| `qpeexact`, `qpeinexact` | US, CE, QPE | Tab. II, fila «QPE» (p. 5; el texto extraído del PDF pone «OPE») | Respaldada (principal) |
| `qft` | US | Tab. II, fila «QFT» (p. 5) | Respaldada (principal) |
| `qftentangled` | US, CE | Tab. II, fila «QFT w. entanglement» (p. 5) | Respaldada (principal) |
| `ghz` | US, CE | Tab. II, fila «GHZ» (p. 5) | Respaldada (principal) |
| `graphstate` | US, CE | Tab. II, fila «Graph State» (p. 5) | Respaldada (principal) |
| `wstate` | CE | Tab. II, fila «W-State» (p. 5) | Respaldada (principal) |
| `qaoa` | US, CE | Tab. II, fila «QAOA» (p. 5) | Respaldada (principal) |
| `vqe_real_amp` | CE, AE | Tab. II, fila «Real Amplitudes» (p. 5) | Respaldada (principal) |
| `vqe_su2` | CE, AE | Tab. II, fila «SU2 Ansatz» (p. 5) | Respaldada (principal) |
| `vqe_two_local` | CE, AE | Tab. II, fila «VQE» (p. 5). El artículo no dice qué ansatz usa su VQE: se asume que corresponde a nuestro `vqe_two_local`, que es el único VQE sin fila propia | Respaldada, con esa salvedad (principal) |
| `bv` | US | **Sin fila en la Tab. II.** Se justifica con la definición de US (p. 3) y con nuestros datos: su F7 marca el bloque `hadamard_inicial`, una H en cada cúbit. No se le asigna UNC: Shen et al. lo marcan en DJ, pero no hay base para trasladarlo a BV | **Asignación propia** (secundaria) |
| `simon` | US, CE | **Sin fila.** US por la definición y el bloque F7 `hadamard_inicial`. CE porque el oráculo de Simon copia el registro de entrada sobre el de salida con CX tras la superposición, lo que entrelaza los dos registros: es el caso de la Fig. 1 (H seguida de CNOT, p. 2) | **Asignación propia** (secundaria) |
| `superdense_coding` | CE | **Sin fila.** El circuito empieza con el par de Bell (H y CX), que es exactamente la Fig. 1 de Shen et al. (p. 2). No se le asigna BE aunque codifique bits con X y Z: la definición de BE (p. 3) es codificar un número en binario con X, no con X y Z sobre un par entrelazado | **Asignación propia** (secundaria) |
| `qnn` | US, CE, AE | **Sin fila.** En MQT Bench, `qnn` es un mapa de características (H y fases) seguido de un ansatz `RealAmplitudes`. CE y AE se toman de la fila «Real Amplitudes» de la Tab. II (p. 5); US, de la capa de H del mapa de características (definición, p. 3) | **Asignación propia** (secundaria) |

**Clases fuera de la tabla.** `bmw_quark_cardinality` (solo `rx`, `rxx` y `rz`: ningún patrón
de Shen et al. se le aplica de forma defendible) y `cdkm_ripple_carry_adder` (la Tab. II solo
marca BE en los sumadores, por codificar la entrada con X, y nuestros `cdkm` no llevan esa
codificación) no tienen patrones esperados.

**Dos niveles de análisis:**

1. **Principal:** solo las clases respaldadas por la Tab. II. Son 14 clases: `dj`, `grover`,
   `ae`, `qpeexact`, `qpeinexact`, `qft`, `qftentangled`, `ghz`, `graphstate`, `wstate`, `qaoa`,
   `vqe_real_amp`, `vqe_su2` y `vqe_two_local` (esta última con su salvedad).
2. **Secundario:** las mismas 14 más las cuatro de asignación propia: `bv`, `simon`,
   `superdense_coding` y `qnn`.

Las cifras del nivel principal se informan primero. Las del secundario van después,
etiquetadas como «incluye asignaciones propias».

**Uso:** la comparación entre los motivos frecuentes (5.5) y los patrones esperados es
**exploratoria y descriptiva**. Para cada clase con patrones esperados se informa cuáles aparecen
en sus 3 motivos más frecuentes, y también cualquier patrón no esperado que aparezca.

**Firmas de puertas.** Las firmas se evalúan sobre la **etiqueta F7 de cada puerta**: la puerta o
el bloque original del que procede. En F4 las puertas están en la base canónica (una `h`
aparece como `rz`·`sx`·`rz`), así que sin la etiqueta no se reconocerían.

| Patrón | Firma |
|---|---|
| US | Puertas con etiqueta `h` o `hadamard_inicial` sobre todos los cúbits activos, antes de la primera puerta de dos cúbits de cada cúbit |
| CE | Una puerta de etiqueta `h` seguida, en el mismo cúbit, de una `cx` o una `cz` cuyo control es ese cúbit (Fig. 1, p. 2) |
| AE | Puertas con etiqueta `ry` |
| QPE | Puertas de los bloques `c-unitary` o `qft_dg` (`ae`), o puertas `cp` (`qpeexact`, `qpeinexact`) |
| UNC | Puertas de un subcircuito seguido de su inverso, según el detector de circuito de Shen et al. (Alg. 2, p. 4), aplicado a la secuencia de etiquetas F7 |
| BE, AMP | Sin firma: ninguna clase los tiene como esperados |

Un motivo «muestra» un patrón si al menos la mitad de sus puertas cumplen la firma.

### 5.3 Gradientes integrados (D2) y métricas

**Implementación (D2):**

- **Código:** la propia (`demo/modelo.py`), validada con un test exacto sobre un modelo lineal.
  Captum no está instalado: añadirlo supondría otra dependencia y adaptar la interfaz del modelo
  sin ganar nada comprobable.
- **Clase explicada:** la real.
- **Referencia:** atributos de nodo a cero, con las aristas fijas.
- **Integral:** suma de Riemann de punto medio con **256 pasos**. Con los 64 pasos de la 11b, el
  error en las clases no predichas llegó al 107 %.
- **Importancia de una puerta:** la suma, con signo, de las atribuciones de sus atributos,
  promediada sobre las 10 semillas.

**Criterio de completitud**, por circuito y semilla, para la clase explicada. Con
Δf = f(x) − f(x′) y e = \|Σ atribuciones − Δf\|:

- **Se acepta si e / \|Δf\| ≤ 5 % o e ≤ 0,05 logits.** El criterio absoluto evita fallar cuando
  Δf es casi 0 y el error relativo se dispara sin que la atribución esté mal.
- **Si no se cumple,** ese circuito y esa semilla se repiten con 1024 pasos.
- **Si sigue sin cumplirse,** el circuito se excluye de las métricas, y se informa cuántos hay
  por clase.
- **Si se excluye más del 5 % de los circuitos,** se para y se pregunta antes de seguir.

**Métricas frente al bloque característico** (las 337 variantes de 5.1):

- **AUROC:** cuánto separa la importancia las puertas del bloque de las demás. Una por circuito;
  los empates cuentan 0,5.
- **Precisión en los k primeros:** con k = número de puertas del bloque, fracción de las k puertas
  más importantes que pertenecen a él.
- **Agregación:** media por clase y después media macro sobre las 7 clases, para que `dj` y `bv`
  (234 de las 337) no dominen. Intervalos por bootstrap de grupos.

**Referencias**, calculadas con las mismas métricas:

- **Importancia aleatoria:** su valor esperado exacto, AUROC 0,5 y precisión igual al tamaño del
  bloque dividido entre el número de puertas, en media por circuito.
- **«Todas las CNOT»:** importancia 1 para `cx` y 0 para el resto. Los empates entran en el AUROC
  con 0,5 y en la precisión por su valor esperado con desempate aleatorio. La misma regla con
  todas las puertas de dos o más cúbits es exploratoria.

**Lectura** (exploratoria): la atribución «localiza el bloque característico» si el intervalo
del 95 % del AUROC macro queda por encima de las dos referencias.

**GNNExplainer y oclusión,** con las mismas métricas:

- **GNNExplainer:** 3 semillas (100, 101 y 102); `GNNExplainer(epochs=200, lr=0.01)` de PyG
  2.8.1; máscara por nodo (`node_mask_type="object"`), sin máscara de aristas.
- **Oclusión:** se quita cada bloque F7 completo y se mide la caída del logit de la clase real.

### 5.4 Umbral de «puertas importantes»

En cada circuito, son importantes las **k puertas de mayor atribución positiva**, con
k = máx(3, ⌈0,10·n_puertas⌉). Las de atribución ≤ 0 nunca lo son.

- **Por qué relativo al circuito:** las atribuciones tienen escalas muy distintas entre
  circuitos. Un umbral absoluto dejaría vacíos los circuitos de logit pequeño.
- **Por qué un mínimo de 3:** con menos no hay subgrafo que buscar.
- **Alternativa descartada:** una fracción fija de la atribución total, porque depende del
  signo de las demás puertas.

### 5.5 Búsqueda de motivos

1. Subgrafos conexos de F4 formados solo por puertas importantes.
2. Huella WL de cada subgrafo: 2 iteraciones; etiqueta de nodo = tipo de puerta + ángulo en 16
   intervalos de π/8. Las puertas sin ángulo tienen su propia etiqueta.
3. Recuento por clase: en cuántos circuitos de la clase aparece cada huella.
4. Dibujo en SVG de los 3 motivos más frecuentes de cada clase.

---

## 6. Desconocidos (`abierto`)

| Pieza | Fijado |
|---|---|
| Vector | El vector resumen del grafo (la entrada de las cabezas) de cada una de las 10 GNN de `abierto` |
| Método principal | Mahalanobis con covarianza compartida. Media por clase de algoritmo y covarianza común con contracción Ledoit-Wolf, las dos con el **train** de `abierto`. Puntuación = distancia a la clase más cercana |
| Secundarios | Probabilidad máxima de la cabeza de algoritmo; energía = −logsumexp de los logits (T = 1) |
| Umbral | Por semilla: el cuantil que acepta el 95 % de los conocidos de val de `abierto` que tienen clase de algoritmo. Son 2190: sin variantes `solo_evaluacion` y **sin los 109 circuitos −1** (D1) |
| Semillas | Cada semilla tiene su propio espacio de vectores. Puntuación, umbral y métricas se calculan por semilla y se informan como media ± desviación (10 semillas). La combinación de las 10 en un conjunto es exploratoria |
| Conjunto desconocido | **471 circuitos** sin variantes `solo_evaluacion` (D7): `hhl` 188, `randomcircuit` 195, `qwalk` 64 y `hrs_cumulative_multiplier` 24. Los 552 con variantes van en una tabla secundaria |
| Circuitos −1 de test | No cuentan como conocidos ni como desconocidos en las métricas principales. Van en una fila propia con su tasa de rechazo (D1) |
| HDBSCAN | `sklearn.cluster.HDBSCAN` (scikit-learn 1.9.1) con `min_cluster_size=10`, `min_samples=5`, `cluster_selection_method="eom"` y distancia euclídea. Se aplica sobre los vectores blanqueados con la covarianza compartida, que reproducen la geometría de Mahalanobis. Por semilla, a los circuitos de test rechazados como desconocidos |
| Métricas | Ver la lista de abajo |

**Métricas:**

- **AUROC**, con desconocido como positivo.
- **Falsos aceptados** al umbral del 95 %: fracción de desconocidos aceptados como conocidos.
- **F1 de la clase «desconocido»** en el problema de 21 clases.
- **Tasa de detección** por algoritmo desconocido.
- **Acierto de familia** en `hhl` (`qft_fase`) y en `hrs_cumulative_multiplier` (`aritmetica`), con
  la cabeza de familia, se detecten o no.
- **Agrupación:** pureza de los grupos (Σ máximo por grupo / puntos agrupados), número de grupos
  y fracción de ruido.

**Por qué esos parámetros de HDBSCAN:**
- `min_cluster_size=10` permite que forme grupo el desconocido más pequeño, `hrs` con 24
  circuitos, sin aceptar como grupo un puñado de circuitos de un mismo circuito base;
- `min_samples=5` reduce la sensibilidad al ruido sin exigir grupos densos.

**Notas:**
- `randomcircuit` es un control negativo, no un algoritmo. Va en el desglose por algoritmo y sin
  acierto de familia, porque no tiene.
- `hrs_cumulative_multiplier` tiene solo 5 grupos, así que su acierto de familia llevará un
  intervalo muy ancho, y se dirá.

---

## 7. Regla de análisis posteriores

- `qcclass evaluar-final` se ejecuta **una vez**. Registra cada acceso al test y a los
  desconocidos en `results/accesos_test.log` y escribe `results/final/`.
- Cualquier análisis que se haga después va en **`results/posterior/`**. Se etiqueta como
  **análisis posterior** en el título, en el JSON y en MLflow, y nunca sustituye una cifra de
  `results/final/`. Esto incluye repetir algo con otro parámetro, otro σ, otro umbral u otra
  lista de clases.
- Si en la fase 17 algo de este plan no se puede ejecutar tal cual (un error de código, por
  ejemplo), se para, se documenta en «Enmiendas» y se pregunta antes de seguir.

---

## 8. Decisiones (punto 7 de la fase 14 y las añadidas en la revisión)

| Id | Decisión | Estado |
|---|---|---|
| D1 | Los circuitos −1 no cuentan al calcular el umbral de desconocidos y van en una fila aparte. Para la cabeza de algoritmo, un −1 (por ejemplo, `draper_qft_adder`) es lo mismo que `hrs_cumulative_multiplier`: un algoritmo sin clase de una familia conocida. Al no tener media de clase propia, contarlos subiría el umbral justo a favor de lo que hay que detectar | Aprobada |
| D2 | Gradientes integrados propios, de la clase real, 256 pasos y completitud con error relativo ≤ 5 % o absoluto ≤ 0,05 logits (5.3). Métricas sobre todos los circuitos y sobre los bien clasificados por las 10 semillas | Aprobada, con los ajustes |
| D3 | Algoritmo 2.1: grupos comunes a los dos modelos; semillas de cada modelo remuestreadas de forma independiente; un modelo determinista no tiene dimensión de semillas. El conjunto que promedia las semillas es exploratorio | Aprobada, con el ajuste |
| D4 | Ruido: «media ± desviación (10 semillas)» en cada cifra y el intervalo del bootstrap aparte. Un modelo determinista lleva «—» en la desviación. Los σ, según la sección 4 | Aprobada |
| D5 | Valor p bilateral del bootstrap (2.1), Holm sobre C1–C3 e intervalos del 95 % sin ajustar junto a la decisión ajustada | Aprobada |
| D6 | Margen de equivalencia de ±1 punto, decidido con el intervalo del 90 % (TOST). Justificación, abajo | Aprobada (±1, no se amplía) |
| D7 | Desconocidos: 471, sin variantes `solo_evaluacion`, como con los conocidos. Los 552, en una tabla secundaria | Aprobada |
| D8 | Dos veredictos independientes por comparación, estadístico y práctico, con la tabla de las seis combinaciones fijada de antemano (2.3). Incluye «inferior» y «inferior, pero equivalente en la práctica» | Aprobada |

### Justificación del margen (D6)

Se calculó con `scripts/preregistro_calculos.py`, cuyos resultados están en
`results/preregistro/anchura_equivalencia.md`:

- **Datos:** las predicciones fuera de bloque de la validación cruzada de `aleatorio` (8071
  circuitos de 1755 grupos), con el algoritmo 2.1.
- **Tamaño de muestra:** en cada réplica se sortean tantos grupos como tendrá el test, 537 en
  `aleatorio` y 548 en `por_tamano`. Así la anchura es la de una muestra del tamaño del test.
- **Semillas de la GNN:** 43 y 44, las nuevas, sin el intento 19 seleccionado. Con la 42 incluida,
  como comprobación, sale casi lo mismo.

| | `aleatorio` | `por_tamano` |
|---|---|---|
| Error típico de d̂ | 0,43 puntos | 0,43 puntos |
| Anchura esperada del intervalo del 95 % | 1,67 puntos | 1,66 puntos |
| Anchura esperada del intervalo del 90 % | 1,41 puntos (±0,70) | 1,39 puntos (±0,70) |
| P(«equivalente») si la diferencia real es 0 | 0,51 | 0,52 |
| P(«equivalente») si la diferencia real es la de validación (−0,33) | 0,40 | 0,40 |
| Margen necesario para un 80 % de probabilidad si la diferencia es 0 | ±1,25 | ±1,25 |

**Qué significa en la práctica:**

- Con el tamaño del test, **el intervalo del 90 % esperado mide ±0,70 puntos** por sí solo.
- Para que quepa entero dentro de ±1, la diferencia observada no puede pasar de **|d̂| ≤ 0,30
  puntos**.
- Por eso, **si la GNN y WL fueran exactamente iguales, la probabilidad de concluir
  «equivalente» sería del 51 %**. Con la diferencia de validación (−0,33), del 40 %.
- Tener un 80 % de probabilidad exigiría un margen de ±1,25.

**Por qué el margen es ±1 y no se amplía:**

- **El margen dice qué diferencia se considera prácticamente nula.** Esa es una pregunta sobre
  el problema, no sobre el tamaño del test, y se fija sin mirar cuánta potencia da.
- **Un punto de F1 macro es una diferencia pequeña en este problema:**
  - unas 3 veces la σ entre semillas de validación (0,36);
  - mucho menos que la distancia entre peldaños (E7, F3 y WL difieren en decenas de puntos);
  - una diferencia menor no cambiaría ninguna conclusión del trabajo.
- **Ampliar el margen hasta que concluir sea probable invertiría la lógica.** «Equivalente»
  pasaría a significar «lo bastante parecido para que el test lo pueda decir», y no «tan
  parecido que da igual».
- **La consecuencia se acepta de antemano:** con este test, «no concluyente» es un resultado
  probable para C1 y C2. Si sale, se informará así, con el intervalo, sin reinterpretarlo.

---

## 9. Etiqueta

Este documento se fija con la etiqueta `preregistro-v1`. `evaluar-final` la exige y comprueba que
`docs/PLAN_ANALISIS.md` no ha cambiado desde ella (salvo la sección «Enmiendas»).

---

## Enmiendas

Todo lo anterior a esta sección es el texto de la etiqueta `preregistro-v1` y no cambia. Cada
enmienda lleva su fecha, el motivo y lo que sustituye.

### Enmienda 1 (8-12-2026): firmas de los patrones (5.2) y regla de validez de los detectores

**Cuándo:** en la fase 16, antes de ejecutar nada sobre los modelos. Solo se había comprobado,
sin ningún modelo, en qué variantes de val de `abierto` aparecen los patrones esperados.

**Motivo:** con las firmas de 5.2, 19 de los 37 pares patrón–clase esperados aparecían en
menos del 90 % de las variantes de su clase. La causa es que esas firmas eran mucho más
estrechas que las definiciones de Shen et al. (en el artículo, US y CE se detectan sobre el
estado, Tab. I). Por ejemplo, CE exigía una `h` seguida de `cx` o `cz`, y quedaba fuera el
entrelazamiento con `cp`, `rzz`, `mcx` o `ry`+`cx`. Las firmas nuevas salen de las definiciones
del artículo (sec. III.B, p. 3, y IV.B, p. 4), no de la tabla de fallos.

**Sustituye** la tabla «Firmas de puertas» de 5.2 por:

| Patrón | Firma |
|---|---|
| CE | Una puerta que crea superposición (`h`, o `ry`, `rx` o `u` con un ángulo de rotación que no es múltiplo de π) seguida, en ese mismo cúbit (la siguiente puerta que actúa sobre él), de una puerta entrelazante de dos o más cúbits que actúa sobre él (`cx`, `cz`, `cp`, `crz`, `rzz`, `mcx`…; los bloques compuestos, como `c-unitary`, se miran por sus puertas). Se marcan las dos puertas |
| US | `h` en todos los cúbits de un registro del circuito (Hadamard sobre cada cúbit, p. 3). Los bloques compuestos (`qft`, `Q`, `hadamard_inicial`…) se descomponen un nivel para buscar dentro. Se marca la primera `h` de cada cúbit del registro |
| AE | Sin cambios: puertas con etiqueta `ry` |
| QPE | Sin cambios: bloques `c-unitary` o `qft_dg`, o puertas `cp` |
| UNC | Algoritmo 2 de Shen et al. sobre las capas ASAP de las **puertas** del circuito (todas las instrucciones descompuestas hasta puertas de la biblioteca estándar de Qiskit, con `mcx` y `mcphase` enteras), no sobre instrucciones enteras. Un subcircuito de i capas se empareja si alguna ventana posterior de i capas es su inversa (`inverse()` de Qiskit; capas en orden inverso). Se mantiene la permisividad del artículo |

Las firmas se aplican sobre las puertas así descompuestas, y cada puerta marcada marca las
puertas canónicas (nodos F4) en que se descompone.

**Contradicciones en la fuente:** si la Tab. II del artículo espera un patrón que su propia
definición no permite en esa clase (por ejemplo, US en GHZ, que solo tiene una `h`), el
detector sigue la definición y la fila se marca como «contradicción en la fuente».

**Regla de validez (fijada antes de repetir la comprobación):** la comprobación de detectores
sobre val de `abierto`, sin modelo, se repite **una sola vez** con estas firmas. Cada par
patrón–clase esperado que aparezca en menos del 90 % de las variantes de su clase queda
excluido de la comparación de 5.2 y se informa como «detector no válido para esta clase» (o
«contradicción en la fuente», si es el caso anterior). Las firmas no se retocan más. La tabla
de la comprobación va en el informe de la fase 16 y se aplica igual en la fase 17.

### Enmienda 2 (9-12-2026): recuento de las variantes de la explicabilidad (5, 5.1 y 5.3) y etiqueta `preregistro-v1.1`

**Cuándo:** antes de la fase 17, sin haber leído nada del test. Recoge la decisión del 8-12
sobre el bloque característico (lectura literal) y lo que la fase 16 mostró en val de
`abierto`.

**Motivo:** las cifras de 5 y 5.1 (556 variantes y, de ellas, 337 con bloque característico) se
contaron por clase y origen, suponiendo que todas las variantes de esas 7 clases llevan la
etiqueta F7 de su bloque. En val no es así:
- las variantes de origen MQT usan otros nombres (la puerta `Oracle` en `dj`; en `grover`, el
  operador `Q` entero) o solo puertas sueltas (`bv`, `simon`);
- 6 variantes de `dj` tienen un oráculo constante sin ninguna puerta.

Además, las variantes solo de familia (−1) no tienen una clase real que explicar. En val de
`abierto` quedaron 533 de 549 variantes con clase, y 318 de ellas con el bloque.

**Sustituye** el recuento de 5, 5.1 y 5.3, **sin cambiar el método:**
- **Variantes de la explicabilidad:** las variantes etiquetadas (F7) de test de `aleatorio`
  que tienen clase de algoritmo. Las −1 quedan fuera.
- **Métricas frente al bloque característico:** solo las variantes de las 7 clases de 5.1 que
  llevan la etiqueta F7 exacta de su bloque y tienen alguna puerta dentro y alguna fuera de él.
  Las demás quedan fuera de esas métricas y se cuentan por clase.
- **Agregación:** la media macro es sobre las clases de 5.1 que tengan alguna variante con
  bloque.
- **Recuentos:** `evaluar-final` informa los reales, que sustituyen a 556 y 337.

**Etiqueta:** el pre-registro con las enmiendas 1 y 2 se fija con la etiqueta `preregistro-v1.1`.
`evaluar-final` la exige y aborta si `docs/PLAN_ANALISIS.md` no es idéntico, byte a byte, al de
esa etiqueta. Esto sustituye la comprobación de la sección 9.
