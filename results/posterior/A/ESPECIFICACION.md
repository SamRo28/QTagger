# Análisis posterior A: especificación (fijada antes de ejecutarlo)

> **Análisis posterior** (sec. 7 del pre-registro). Aprobado por el responsable el 9-12-2026
> con esta especificación y esta regla de lectura, que se versionan **antes** de ejecutarlo.
> No sustituye ninguna cifra de `results/final/`.

## Pregunta

¿La detección de desconocidos de la fase 17 (Mahalanobis sobre el vector resumen de la GNN:
AUROC 98,8 ± 0,3, falsos aceptados 0,2 ± 0,3) es mérito de la representación que aprende la
GNN, o la consigue igual un detector idéntico sobre características WL, que no se aprenden?

## Características

- **Histograma WL del finalista de WL** (`linea_base_v1.wl.hist_gradient_boosting.algoritmo.r2`,
  `results/modelos_finales/linea_base/aleatorio/wl/modelo.json`): iteraciones 0 a **h = 3**
  (`WLFeatures.matrix(3)`), con los mismos ajustes WL de `configs/experimentos/linea_base.yaml`
  que usó la evaluación final.
- **Columnas:** la regla del finalista (`lineabase.clasificadores.prepare`): columnas presentes
  en al menos **5 circuitos** (`min_circuitos`) de la parte de entrenamiento, y de ellas las
  **2048 más frecuentes** (`columnas_wl`; empates por índice). La parte de entrenamiento es la
  del detector: el train de `abierto`. No se reutilizan las columnas del modelo de `aleatorio`,
  elegidas con train + val, porque el val de `abierto` fija el umbral.
- Se leen `h`, `min_circuitos` y `columnas_wl` del `modelo.json` del finalista, sin escribirlos
  a mano.

## Detector (el mismo de la fase 16)

`puesta_a_punto.desconocidos.fit_detector`, sin cambios:

- una media por clase de algoritmo y una covarianza compartida con encogimiento Ledoit-Wolf,
  las dos con los **5881 circuitos del train de `abierto`** con clase (los mismos de la fase 16);
- puntuación: distancia a la media de clase más cercana (alta = desconocido);
- **umbral:** el cuantil que acepta el **95 %** de los **2190 conocidos de val de `abierto`**
  (`aceptacion` de `configs/experimentos/puesta_a_punto.yaml`).

Solo la puntuación de Mahalanobis: WL no tiene logits, así que no hay probabilidad máxima ni
energía. WL es determinista: una sola ejecución, sin semillas.

**Variante secundaria (fijada también ahora):** PCA a **128 dimensiones** (la dimensión del
vector resumen de la GNN), ajustada con los vectores WL de esos 5881 circuitos de train
(`sklearn.decomposition.PCA`, `svd_solver="full"`), y el mismo detector sobre la proyección.

## Filas evaluadas

Las de la sección 6 en `results/final/`: test de `abierto`, **2262 conocidos**, **471
desconocidos** (`hhl` 188, `hrs_cumulative_multiplier` 24, `qwalk` 64, `randomcircuit` 195)
y **106 circuitos −1**; las 552 con variantes `solo_evaluacion`, en la tabla secundaria. Leer
sus circuitos para calcular las características WL es un acceso al test y a los desconocidos:
queda en `results/accesos_test.log` con `posterior=A`.

## Cifras

Para la especificación principal y la secundaria, la tabla de la sección 6:

- AUROC (conocidos frente a desconocidos), falsos aceptados, conocidos aceptados, rechazo de los
  −1 y detección por algoritmo desconocido (también con las variantes);
- F1 «desconocido» (21 clases) con el clasificador WL finalista de `aleatorio`, cuyas
  predicciones guardadas cubren exactamente las filas conocidas y −1 del test de `abierto`;
- al lado, las cifras de la GNN de `results/final/` (media ± desviación de sus 10 semillas).

**Diferencia de AUROC GNN − WL** con el remuestreo de D3: grupos (`group_id`) de las filas
conocidas y desconocidas, y las 10 semillas de la GNN con reemplazo, con sus puntuaciones de
Mahalanobis guardadas en `results/final/desconocidos/s*.csv` (comprobadas por SHA-256 contra
la copia de seguridad); 10000 remuestreos; intervalo del 95 %. Sin valor p ni veredicto.

## Regla de lectura (fijada ahora)

Se lee **solo con la especificación principal** y con el AUROC puntual:

- **Si el AUROC de WL queda a menos de 1 punto del de la GNN, o por encima**, la detección de
  desconocidos **no es mérito específico de la GNN**: unas características que no se aprenden
  la consiguen igual con el mismo detector.
- **Si queda más de 1 punto por debajo**, la representación de la GNN **aporta** a la
  detección.

El intervalo de la diferencia, los falsos aceptados, la detección por algoritmo y la variante
con PCA se informan como descripción y no cambian la lectura.
