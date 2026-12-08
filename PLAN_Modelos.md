# Plan de construcción: fases de modelos (9 a 18)

> **Instrucciones para la IA que ejecute este plan.**
>
> - Lee el documento entero y `docs/DECISIONES.md` antes de escribir código.
> - Trabaja **fase a fase**. Al terminar cada fase, ejecuta sus comprobaciones y sus tests, enséñame un resumen y **espera mi confirmación** antes de pasar a la siguiente.
> - No inventes APIs: comprueba la versión instalada de cada librería y adapta el código. Si algo del plan no encaja con la API real o puede mejorarse claramente, **detente y pregúntame**.
> - Regla absoluta: **nada se evalúa en test ni en los desconocidos hasta la fase 17**, y solo mediante `qcclass evaluar-final`. Cualquier análisis posterior a la fase 17 se guarda aparte y se etiqueta como «análisis posterior».

---

## Estado actual (8 de diciembre de 2026)

**Comprueba este estado con `docs/FASES.yaml` y el historial de git antes de hacer nada.**

- **Cerradas:** fases 9, 10, 11, 11b, 12, 13, 14 y 15. La 13 se cerró el 7-12 (la red convolucional 1D no se hizo; **no** se regeneró `codigo.json`). La 14 se cerró el 7-12 con la etiqueta `preregistro-v1`: desde ella, `docs/PLAN_ANALISIS.md` solo cambia con «Enmiendas» fechadas.
- **Fase 15, cerrada el 8-12:** modelos finales entrenados con el commit 8be6407, sin evaluar nada en test. Los 50 de la GNN (5 protocolos × semillas 100–109) están en `results/modelos_finales/gnn/` del **rtx3050**; los 84 de la línea base, en `results/modelos_finales/linea_base/` del **m3pro**. No se versionan: la fase 16 (sobre `abierto`) se hace en el rtx3050. WL resultó determinista: un modelo por protocolo.
- **Fase 16, cerrada (8-12):** explicabilidad y umbral de desconocidos en val de `abierto` (resultados en DECISIONES.md, 8-12), tras la enmienda 1 del pre-registro (firmas de patrones y regla de validez de los detectores). **Siguiente: fase 17, evaluación final única** con `qcclass evaluar-final` (primer acceso a test y a los desconocidos).
- **Hecho antes de la fase 16:** con MLflow caído, comprobarlo como mucho una vez por minuto, no en cada época; `faulthandler` activado y código de salida en el relanzador (corte sin traceback del 8-12); copia de los modelos de la línea base en MLflow y comprobación por SHA-256 de todas las copias (EQUIPOS.md).

**Resultados hasta ahora** (todos en validación; el test sigue sin abrirse):
- **Línea base:** WL con macro-F1 de 97,7 % en validación cruzada; E7, 57,3 %; F3, 84,8 %.
- **Búsqueda (fase 12):** el mejor es el intento 19, una GINE 128×5 sin nodo virtual, con media+máx., 100 épocas, tasa de aprendizaje 7,2e-4, dropout 0,05, λ 0,36 y regularización 1,5e-3. Macro-F1 de 97,91 ± 0,6, empatado con WL dentro del ruido.
- **Ablaciones (fase 13):**
  - grafo de cúbits en vez de grafo de puertas: −9 puntos;
  - sin ángulos: −3 a −4 puntos;
  - solo aristas hacia delante: −0,4, «dudosa» en los dos protocolos;
  - roles, dirección, cabeza de familia y Jumping Knowledge: sin efecto medible.
  - sensibilidad sin la semilla 42 del completo (exploratoria): el intento 19 saca +0,49 puntos a las semillas nuevas. Los efectos del grafo y de los ángulos se mantienen. JK y la cabeza de familia salen ligeramente a favor de quitarlas, pero no es concluyente, porque depende del σ que se use. La configuración no cambia.

**Lecciones que obligan en las fases siguientes:**
- **Ruido de entrenamiento:** la GPU no es determinista. Con la misma semilla, el F1 de un bloque varía con σ ≈ 0,28 puntos; con semillas distintas, σ ≈ 0,36 (validación cruzada) y 0,29 (`por_tamano`). Toda cifra final va como media ± desviación sobre las 10 semillas.
- **Nunca reutilices una ejecución seleccionada como muestra en una comparación.** Reutilizar el intento 19, el mejor de 50, como semilla del completo sesgó las ablaciones (maldición del ganador). Los modelos finales son siempre entrenamientos nuevos.
- **Precisión:** se entrena en float32; la precisión mixta está desactivada.
- **rtx3050 (WSL):** ha tenido tres paradas largas: dos apagados de WSL en la fase 12 y la del 3-12, sin apagado y causada por MLflow (el arranque esperaba al servidor; corregido en la fase 15: los entrenamientos ya no esperan a MLflow).
- **Cierre de cada fase:** `qcclass enviar-pendientes` debe acabar sin nada en cola en cada equipo que haya entrenado. Antes de cada lanzamiento largo:
  - confirma conmigo que `.wslconfig` tiene `vmIdleTimeout=-1` y `instanceIdleTimeout=-1`, y que Windows no entrará en reposo ni se actualizará;
  - usa tmux y el relanzador;
  - los puntos de guardado se escriben con fsync y se reanuda desde ellos.
- **m1pro:** aloja los servidores de MLflow y Optuna en 192.168.1.135 (IP reservada en el router, con la dirección wifi privada desactivada). No hagas `pull` en un equipo mientras entrena.
- **QTaggerDemo, en pausa hasta la fase 18:**
  - en cada cierre de fase solo se actualiza `docs/FASES.yaml`;
  - la exportación de la demo y `codigo.json` se regeneran una sola vez, en la fase 18;
  - no toques las explicaciones de `docs/codigo/` hasta entonces.
- **La red convolucional 1D** (fase 13, punto 5) no se hace salvo que yo lo pida.

---

## 0. Contexto y decisiones de diseño

La etapa de datos (fases 1 a 8) está terminada y la medición de rendimiento está hecha. Las decisiones de diseño de los modelos se tomaron paso a paso y están razonadas en el documento del proyecto. Aquí se resumen las que condicionan el código.

| Tema | Decisión |
|---|---|
| Versionado | Etiqueta git por versión del dataset y `data/VERSION.json` con huellas. Esta etapa crea `dataset-v1.1` |
| Test | Protegido con `--evaluar-test` y registro en `results/accesos_test.log`. Esto se amplía al conjunto `desconocido` |
| Registro de experimentos | MLflow con servidor en el M1 Pro, más un resumen Markdown versionado en git |
| Unidad de evaluación | Por circuito, con intervalos por bootstrap de grupos (se remuestrean grupos completos) |
| Métrica principal | **F1 macro de algoritmo**. Secundarias: exactitud balanceada, exactitud, top-3, MCC y matriz de confusión. Las mismas métricas para la familia |
| Selección de hiperparámetros | Validación cruzada por grupos, 5 bloques, sobre train + val del protocolo `aleatorio`, con 1 semilla por bloque. Los hiperparámetros elegidos se reutilizan en todos los protocolos |
| Modelos finales | 10 semillas, entrenados con train + val y número de épocas fijo. **Excepción: el protocolo `abierto` se entrena solo con train**, porque su val se usa para fijar el umbral de desconocidos y poner a punto la explicabilidad |
| Etiquetas | −1 = solo familia (la cabeza de algoritmo lo ignora). −2 = desconocido (nunca se entrena). Las variantes `solo_evaluacion` nunca entran en train ni en las métricas principales |
| Línea base | Tres peldaños: solo tamaño (E7), F3 y WL. Tres clasificadores en cada uno: regresión logística, Random Forest y HistGradientBoosting. Optuna con 50 intentos |
| GNN | GINE o GATv2; 64 o 128 dimensiones; de 3 a 8 capas; residuales, normalización y Jumping Knowledge fijos; nodo virtual opcional; aristas en ambos sentidos con la dirección marcada; agregación media + máximo o atención (sin suma); dos cabezas con L = L_alg + λ · L_fam |
| Entrenamiento | AdamW; calendario en coseno con calentamiento; dropout y regularización de pesos; sin suavizado de etiquetas; épocas fijas (50, 100 o 150) elegidas por Optuna; lotes de 100 000 nodos; precisión mixta (sujeta a comprobación); 4 procesos de carga; puntos de guardado en cada época |
| Búsqueda | 50 intentos, TPE, recorte por mediana tras 10 intentos completos, base de datos de Optuna compartida en el M1 Pro |
| Ablaciones | Seis ablaciones medidas sin tocar el test. Red convolucional 1D sobre F6 con prioridad baja |
| Explicabilidad | Gradientes integrados promediados sobre 10 semillas, contrastados con GNNExplainer y oclusión de bloques. Métricas: AUROC y precisión en los k primeros, frente a importancia aleatoria y la regla «todas las CNOT». Motivos frecuentes por huella WL. Definiciones fijadas en el pre-registro |
| Desconocidos | Mahalanobis como método principal; probabilidad máxima y energía como secundarios. Umbral que acepta el 95 % de los conocidos de val. Familia de `hhl` y `hrs`. Agrupación con HDBSCAN y medida de pureza |
| Cierre | Pre-registro en `docs/PLAN_ANALISIS.md` con etiqueta git; en test solo los finalistas; bootstrap pareado por grupos (10 000 remuestreos), tres comparaciones principales y corrección de Holm |

**Equipos:**

- **RTX 3050 de portátil, 4 GB, en WSL2** (`rtx3050`): equipo principal de la GNN. Una época de la red de referencia tarda 3,7 s con precisión mixta y 4 procesos de carga. WSL2 tiene 11 GB de RAM (configurado en `.wslconfig`).
- **MacBook Pro M3 Pro, 18 GB** (`m3pro`): línea base, WL, análisis y, si hace falta, entrenamiento de la GNN **en CPU**. MPS queda descartado porque resultó más lento que la CPU.
- **MacBook Pro M1 Pro, 16 GB** (`m1pro`): servidor de MLflow y de la base de datos de Optuna. Debe estar encendido y sin entrar en reposo mientras haya experimentos en marcha.

---

## Fase 9. Infraestructura común

### Tareas

1. **`dataset-v1.1`**
   - Crea `data/splits/aleatorio_bloques.csv` (`group_id`, `bloque` de 0 a 4) con `StratifiedGroupKFold` sobre train + val del protocolo `aleatorio`, estratificado por etiqueta y con semilla fija. Las variantes `solo_evaluacion` heredan el bloque de su grupo, pero nunca se entrenan.
   - Amplía `data/VERSION.json` con la huella del archivo de bloques y con las versiones de Python, Qiskit, MQT Bench, torch, PyTorch Geometric, NumPy, scikit-learn y Optuna.
   - Haz que `qcclass verificar` lo compruebe todo y crea la etiqueta git `dataset-v1.1`.
2. **Servidores en el M1 Pro**
   - Un servidor de MLflow accesible desde la red local, con su base de datos y los artefactos en el disco del M1 Pro, servidos a través del propio servidor.
   - Una base de datos de Optuna compartida, accesible desde los otros dos equipos. Elige la opción que soporte la versión instalada de Optuna (una base de datos relacional en servidor, o el proxy de almacenamiento de Optuna si existe en esa versión) y justifícalo en `docs/DECISIONES.md`.
   - Comandos para arrancar y parar los servidores (`make servidores`, `make parar-servidores`) e instrucciones para evitar el reposo del M1 Pro.
   - Los clientes se configuran con variables de entorno en un `.env` no versionado: `QCCLASS_MLFLOW_URI` y `QCCLASS_OPTUNA_STORAGE`. Si no se puede conectar, el programa aborta con un mensaje claro; nunca registra en local en silencio.
   - Un comando `qcclass ping` que compruebe la conexión con ambos servidores.
3. **Módulo de evaluación común** (`src/qcclass/evaluacion/`)
   - Métricas: F1 macro (principal), exactitud balanceada, exactitud, exactitud top-3, MCC y matriz de confusión, para algoritmo y para familia.
   - Reglas de exclusión: −2 nunca cuenta en las métricas de conocidos; −1 solo cuenta en familia; `solo_evaluacion` se excluye de las métricas principales.
   - Desgloses por nivel, por tamaño, por `construccion_mcx` (grover), por `tipo_oraculo_dj` (dj) y por familia.
   - Agregación de predicciones fuera de bloque (validación cruzada).
   - Bootstrap por grupos (10 000 remuestreos) para intervalos del 95 %, bootstrap **pareado** por grupos para diferencias entre dos modelos, y corrección de Holm.
   - Salida en JSON y Markdown.
   - Tests con datos sintéticos, que incluyan los dos ejemplos didácticos del diseño:
     - 300 DJ y 30 QFT, con la mitad de los QFT confundidos con DJ: exactitud 95,5 %, exactitud balanceada 75 % y F1 macro 82,1 %.
     - 300 DJ, 30 QFT y 30 GHZ, con 60 DJ llamados QFT: exactitud balanceada 93,3 % y F1 macro 79,6 %.
4. **Protección del test.** Amplía `--evaluar-test` y el registro de accesos para que cubran también el conjunto `desconocido` de `abierto.csv`. Solo `qcclass evaluar-final` (fase 17) puede usarlo.
5. **Utilidades de entrenamiento.**
   - Semillas globales.
   - Puntos de guardado en cada época y reanudación tras un corte.
   - Registro de la información del equipo, reutilizando lo de `qcclass medir`.
   - Registro en MLflow, en cada ejecución, de la versión del dataset, el commit de git, el equipo y la configuración completa.
6. Renombra en `results/medicion/` el equipo `rtx3035` a `rtx3050`.

### Comprobación

- Tests en verde; `qcclass verificar` correcto en los tres equipos.
- `qcclass ping` funciona desde la RTX 3050 y desde el M3 Pro.
- Una ejecución de prueba aparece en la interfaz de MLflow.
- Un estudio de Optuna de prueba recibe 2 intentos desde la RTX 3050 y 2 desde el M3 Pro, y los cuatro aparecen en el mismo estudio.

---

## Fase 10. Línea base (en el M3 Pro)

### Tareas

1. **Peldaños.**
   - **Solo tamaño (E7):** `n_qubits`, `profundidad`, `n_puertas` de F3.
   - **F3 completo.**
   - **WL:**
     - Etiqueta inicial de cada nodo: tipo de puerta, más el ángulo discretizado en las `rz`. Por ejemplo, múltiplos de π/16 y una categoría «otro»; justifica la elección.
     - El rol de control o destino entra como etiqueta de la arista.
     - Número de iteraciones h ∈ {1, 2, 3} como hiperparámetro.
     - Vector de frecuencias normalizado por el número de nodos, con *hashing* a dimensión fija (por ejemplo, 2^14) para no construir un vocabulario que mire datos de validación.
2. **Clasificadores.**
   - Regresión logística multinomial con estandarización.
   - Random Forest.
   - HistGradientBoosting.
   - Pesos de clase calculados sobre la parte de entrenamiento de cada bloque, con la misma fórmula y el mismo tope (3 × mediana) que `balanceo_aleatorio.json`.
3. **Objetivos.** Algoritmo (`y_algoritmo` ≥ 0) y familia (`y_familia` ≥ 0, incluidas las filas con −1). Una búsqueda por peldaño, clasificador y objetivo: 18 estudios.
4. **Optuna.** 50 intentos por estudio, TPE con semilla y objetivo = F1 macro medio de la validación cruzada de 5 bloques. Define espacios de búsqueda razonables y documéntalos.
5. **Salidas.**
   - Predicciones fuera de bloque del mejor intento de cada estudio.
   - Tabla resumen.
   - **Finalistas:** el mejor clasificador de cada peldaño según el F1 macro de algoritmo en validación cruzada.
   - Importancia por permutación de los finalistas.
   - Todo en MLflow y en `results/baseline/RESUMEN.md`.

### Comprobación

Test de integración con `data_mini`; resultado de E7 visible en el resumen. **Sin test.**

---

## Fase 11. Implementación de la GNN

### Tareas

1. **Transformaciones de aristas.**
   - Por defecto: ambos sentidos, con un atributo de dirección (adelante o atrás), además del rol de control o destino.
   - Variantes para las ablaciones: `solo_adelante`, `sin_direccion`, `sin_rol` y `sin_angulos` (seno y coseno a cero).
2. **Modelo** (`src/qcclass/modelos/gnn.py`), con configuración en un *dataclass*:
   - `tipo_capa` {gine, gatv2}, ambas leyendo `edge_attr`; `dim` {64, 128}; `capas` de 3 a 8; `dropout`.
   - `nodo_virtual` (sí/no); `agregacion` {media_max, atencion}; `jumping_knowledge` (sí por defecto, desactivable para la ablación).
   - Residuales y normalización en todas las capas.
   - Dos cabezas: algoritmo (20 clases) y familia (6). `lambda_familia` (0 para la ablación).
   - **Trazas:** si se le pide, el `forward` devuelve además un diccionario con los vectores de cada nodo en cada capa, el estado del nodo virtual, la salida de Jumping Knowledge, el vector resumen del circuito, los logits y probabilidades de ambas cabezas y los pesos de atención (de GATv2 y de la agregación por atención, si existen). Lo usan la explicabilidad, los desconocidos y el proyecto visual futuro.
   - Un método que describa la arquitectura: capas, dimensiones y parámetros por capa.
3. **Pérdida.** Entropía cruzada de algoritmo con `ignore_index=-1` más λ · entropía cruzada de familia, ambas con pesos de clase calculados sobre los datos de entrenamiento de cada ejecución. Comprueba que ningún −2 entra en el entrenamiento.
4. **Entrenamiento.**
   - AdamW; calendario en coseno con calentamiento (5 % de las épocas).
   - Sampler por presupuesto de nodos (100 000) y 4 procesos de carga (configurable por equipo).
   - Precisión mixta en CUDA. Dispositivo: CUDA si está disponible y, si no, CPU. MPS desactivado por defecto, con el motivo documentado.
   - Puntos de guardado en cada época y reanudación.
   - Registro por época en MLflow: pérdida, F1 en el bloque o conjunto de evaluación cuando exista, tiempo, memoria de GPU y temperatura.
5. **Comprobación de la precisión mixta.** Entrena la configuración de referencia (GINE, 64 dimensiones, 3 capas, 100 épocas) en el bloque 0, con y sin precisión mixta. Si el F1 macro difiere en más de 1 punto, desactívala por defecto y regístralo en `docs/DECISIONES.md`.
6. **Tests:**
   - Formas de las salidas y de las trazas.
   - `ignore_index` y exclusión de −2.
   - Que el sampler respete el presupuesto.
   - Que reanudar desde un punto de guardado dé el mismo estado que el entrenamiento continuo (con tolerancia).
   - Entrenamiento corto con `data_mini` en CPU.

### Comprobación

Entrena la configuración de referencia en un bloque en la RTX 3050 y compara el tiempo por época con la medición (unos 3,7 s, más la evaluación).

---

## Fase 11b. Contrato de datos para QTaggerDemo y exportación provisional (en paralelo a la fase 12)

**Contexto.** QTaggerDemo es una web estática en React, en un repositorio aparte, que explica el proyecto de forma visual. Su laboratorio anima 12 escenas:

1. carga;
2. circuito con sus bloques;
3. aplanado;
4. circuito → grafo;
5. puerta → vector;
6. capa de entrada;
7. paso de mensajes capa a capa;
8. Jumping Knowledge;
9. agregación global;
10. predicción;
11. explicación;
12. ¿desconocido?

Tiene además un modo «seguir una puerta» que acompaña a una puerta concreta por todo el recorrido. **El esquema de datos vive en QTagger** y es la fuente única de verdad: QTaggerDemo genera sus tipos a partir de una versión etiquetada.

**Restricciones:**

- Se ejecuta en el m3pro (CPU), sin interrumpir la búsqueda de la fase 12.
- No se modifican los módulos de entrenamiento ni nada que cambie la huella de los entrenamientos.
- No se hace `pull` en rtx3050 ni en m1pro mientras dure la búsqueda.
- No se usan ni el test ni los desconocidos.
- Todo lo exportado se marca como provisional.

### Tareas

1. **Esquema** en `esquema/demo/` (JSON Schema, `schema_version` 0.1.0):
   - `circuito.schema.json`, un archivo por circuito, con estas partes:
     - `model`: versiones y arquitectura (capas, dimensiones, parámetros por capa);
     - `circuit`: algoritmo, familia, nivel, cúbits, profundidad y origen;
     - `original`: instrucciones de F1 con su columna en el dibujo y los bloques (id, nombre, cúbits, columna inicial y final);
     - `canonical`: puertas de F2 con índice de nodo en F4, tipo, cúbits, columna, ángulo y bloque de origen, más la extensión de cada bloque en columnas canónicas, para animar el aplanado;
     - `graph`: aristas con dirección y rol, y atributos de cada nodo con sus nombres;
     - `trace`: índice del binario, coordenadas 2D de cada nodo en cada capa y pesos de atención si existen;
     - `prediction`: probabilidades de algoritmo y familia;
     - `explanation`: importancia por puerta (media y desviación), importancia por bloque y método;
     - `unknown`: distancias por clase, umbral, veredicto y posición en el mapa 2D global.
   - Binario `trazas.bin` en float16 *little-endian*. El JSON incluye un índice (nombre, desplazamiento y forma) para: atributos de entrada [N, F], salida de la capa de entrada [N, D], cada capa [N, D], nodo virtual [L, D] si existe, Jumping Knowledge y vector resumen.
   - Coordenadas 2D: PCA por capa, **alineada con la capa anterior** (Procrustes) para que la animación sea continua y no dé saltos por giros o reflejos de la proyección.
   - Disposición en columnas: cada puerta en la primera columna libre de **todo el rango** de cúbits entre el menor y el mayor que toca (así la línea de una CX no cruza otra puerta de su columna), calculada para F1 y para F2. La variante «solo sus cúbits» queda disponible con `columnas_por_rango: false`.
   - `global.schema.json`: clases y familias con su estado, mapa 2D de referencia, matrices de confusión, escalera de líneas base, curvas de entrenamiento, historial de Optuna, ablaciones, decisiones y versiones.
   - Modelos pydantic con validación, ejemplos válidos en los tests y etiqueta git `esquema-demo-v0.1.0`.
2. **Exportación provisional** (`qcclass exportar-demo --provisional`):
   - Modelo: la referencia de la fase 11 (GINE 64×3, bloque 0).
   - Galería:
     - un Grover pequeño (3–4 cúbits de búsqueda) como circuito principal;
     - uno por familia;
     - un error de la red, si lo hay;
     - todos **de la validación del bloque 0**, cuyos grupos no vio ese modelo;
     - y, como ejemplo de «desconocido», un circuito aleatorio generado en ese momento con semilla fija y registrada, que no forma parte del dataset.
   - Criterios de legibilidad para elegir los circuitos de la galería (principal aparte), en este orden: (1) ningún algoritmo reservado del protocolo `abierto` (`simon`, `qwalk`, `hhl`), porque en la historia de la demo son los que la red nunca ha visto; (2) como mucho 10 cúbits; (3) entre 30 y 400 puertas canónicas, lo más cerca posible de 120; (4) si ningún circuito de la familia cumple (3), el más cercano a ese rango que cumpla (1) y (2). Entre los que empaten, el mejor clasificado.
   - El modelo puede reentrenarse en el m3pro con la misma configuración si el de la fase 11 no está en esa máquina; se registra en un experimento de MLflow propio de la demo, nunca en los de las fases 11 o 12.
   - Desconocidos provisionales: Mahalanobis con medias y covarianza de la parte de entrenamiento del bloque 0, y umbral que acepta el 95 % de los conocidos de su validación.
   - Explicación provisional: gradientes integrados con el modelo de referencia.
   - Global provisional: clases, familias, escalera de líneas base (resultados reales de validación cruzada), estadísticas del dataset y medición. Lo que aún no exista queda vacío y marcado.
   - Criterios de selección documentados. Todo lleva `provisional: true`.
   - Salida en `exports/demo/provisional/`, con un límite orientativo de 2 MB de JSON y 5 MB de binario por circuito.

### Comprobación

Todo valida contra el esquema y los tamaños están dentro del límite. Un test reconstruye un vector desde el binario y coincide con el que da el modelo.

### Ampliación: esquema 0.1.1 con las fases del proyecto

Para la página de fases de QTaggerDemo:

1. Crea `docs/FASES.yaml`, con una entrada por fase (1–18 y 11b) en orden: `id`, `grupo`, `nombre`, `estado` (`closed`, `running` o `pending`), `inicio`, `cierre`, `commit_cierre`, `equipos`, `horas_perdidas` (opcional) y `metricas`. Cada métrica lleva valor, desviación si la hay, unidad y archivo de origen, y solo puede ser una cifra que ya esté en un informe o un RESUMEN.md.
   - Fechas y commits: sácalos del historial de git.
   - Grupos: `data` (1–8), `foundations` (9–10), `network` (11, 11b y 12), `understanding` (13–14), `verdict` (15–17) y `sharing` (18).
2. Añade al esquema la sección `phases` de `global.json`, con lo anterior más:
   - `compute_hours` por equipo: la suma de la duración de las ejecuciones de MLflow de cada fase, o `null` si no se registró;
   - `decision_ids`: los ids de las filas de `DECISIONES.md` de esa fase, tal como ya salen en la sección de decisiones.
   Es un cambio aditivo: `schema_version` 0.1.1 y etiqueta `esquema-demo-v0.1.1`.
3. **Cada commit de cierre de fase actualiza `docs/FASES.yaml`.** La exportación de la demo no se regenera hasta la fase 18.

### Ampliación: el código explicado (`codigo.json`, esquema 0.1.2)

Para la sección «Code» de QTaggerDemo. Es un mapa navegable del paquete con explicaciones didácticas. **No se escribe a partir de los docstrings ni cambia el código**: las explicaciones viven fuera de él, así que no alteran la huella de los entrenamientos.

1. **Explicaciones**, en `docs/codigo/explicaciones.yaml` y en inglés, una por id completo (por ejemplo, `qcclass.formatos.grafo_dag.circuit_to_graph`).
   - **Módulo:** `summary`, `inputs` y `outputs`, en una frase cada uno.
   - **Clase, función o método públicos:**
     - `title` (qué hace, en pocas palabras) y `plain` (una o dos frases para alguien sin formación técnica);
     - `analogy` (opcional);
     - `steps` (de 3 a 6 pasos, en el orden en que ocurren);
     - `inputs` (nombre y explicación de cada uno) y `output`;
     - `why` (por qué está hecho así) y `decision_ids` (los ids de `DECISIONES.md` que lo justifican);
     - `key_lines`: de 2 a 4 líneas clave, contadas desde el inicio de la función, con su nota;
     - `see_also`: escena del laboratorio o página de la demo;
     - `source_hash`: la huella del código en el momento de escribirla.
   - **Privados** (los que empiezan por `_`): solo `title` y `plain` en una línea, más `source_hash`.
   - Cada explicación tiene que poder comprobarse leyendo el código: nada de comportamientos supuestos.
2. **Recorridos guiados**, en `docs/codigo/recorridos.yaml`: `id`, `title`, `text` y paradas (id del nodo y una frase). Para empezar, tres:
   - del circuito al grafo;
   - un paso de entrenamiento;
   - del modelo a la web.
3. **`qcclass exportar-codigo`**, que analiza `src/qcclass/` **con `ast`, sin importar ningún módulo**, y escribe `codigo.json` con:
   - **nodos** (paquete, módulo, clase, función o método): ruta, líneas, número de líneas, si es público o privado, firma y, en clases y funciones, el código fuente. Todos los nodos llevan su `source_hash`: en funciones y métodos, el del código completo normalizado; en módulos y clases, el de su parte pública (nombres, firmas y clases base);
   - **aristas**: importaciones, llamadas resueltas dentro del paquete (aproximadas, y marcadas así) y herencia;
   - **comandos de la CLI** con su función de entrada;
   - **evolución por fases**: para cada fase cerrada de `FASES.yaml`, qué nodos existían en su `commit_cierre` (leídos con `git show`, **sin checkout**). De ahí salen la fase en que nació cada nodo y las fases que lo cambiaron. Un módulo nace con su primera clase o función, no con el archivo vacío. Las fases que comparten commit de cierre (1–4) comparten instantánea;
   - **disposición fija del mapa**: posiciones guardadas en `docs/codigo/disposicion.json`; en cada exportación solo se colocan los nodos nuevos. Así, al avanzar de fase, los nodos aparecen en su sitio y no se recoloca todo;
   - **estado de cada explicación**: `fresh` (la huella coincide), `stale` (el código cambió después) o `missing`, más los totales;
   - las explicaciones y los recorridos fusionados.
4. **Esquema** `esquema/demo/codigo.schema.json`. Es un archivo nuevo, así que el cambio es aditivo: etiqueta `esquema-demo-v0.1.2`.
5. **Escribir las explicaciones** por capítulos, en el m3pro y sin parar los entrenamientos:
   - primero datos (fases 1–8);
   - después evaluación, línea base y modelos;
   - por último, la exportación de la demo.
   Al terminar cada capítulo, enséñame un recorrido y 10 explicaciones elegidas al azar para revisarlas.
6. **`codigo.json` no se regenera en los cierres de fase.** Se genera una sola vez, al final del proyecto (tras la fase 18), y en ese momento se actualizan todas las explicaciones `stale` y se escriben las `missing`. Mientras tanto, la demo usa el último `codigo.json` publicado.

---

## Fase 12. Búsqueda de hiperparámetros de la GNN

### Tareas

1. **Estudio** `gnn_aleatorio_v1` en el almacenamiento compartido. TPE con semilla. Recorte por mediana a partir de 10 intentos completos.
   - Valores intermedios: el F1 macro tras cada bloque y, dentro del primer bloque, también cada 10 épocas.
2. **Espacio de búsqueda:**

   | Hiperparámetro | Valores |
   |---|---|
   | `tipo_capa` | gine, gatv2 |
   | `dim` | 64, 128 |
   | `capas` | 3 a 8 |
   | `nodo_virtual` | sí, no |
   | `agregacion` | media_max, atencion |
   | `lambda_familia` | 0,2 a 1 |
   | Tasa de aprendizaje | 0,0001 a 0,003 (logarítmica) |
   | `dropout` | 0 a 0,5 |
   | Regularización de pesos | 0,000001 a 0,01 (logarítmica) |
   | Épocas | 50, 100, 150 |

   Fijos: residuales y normalización, Jumping Knowledge, aristas en ambos sentidos con dirección, lotes de 100 000 nodos, AdamW, coseno con calentamiento y precisión mixta según la fase 11.
3. **Objetivo:** F1 macro medio de algoritmo en los 5 bloques, con 1 semilla por bloque. Registra también el de familia.
4. **Guarda**, de cada intento completado, los modelos de los 5 bloques (último punto de guardado) y sus predicciones fuera de bloque.
5. **Equipos.** Empieza solo con la RTX 3050. Tras 10 intentos, estima el tiempo restante. Si supera dos días, **avísame** antes de añadir el M3 Pro (CPU) como segundo trabajador.
6. **Salidas.**
   - `configs/experimentos/gnn_mejor.yaml`.
   - Informe con el historial, la importancia de los hiperparámetros y gráficos de coordenadas paralelas, guardados también como datos (CSV) para el proyecto visual.
   - Comparación exploratoria, con las predicciones fuera de bloque, entre la GNN y los finalistas de la línea base.
7. **Punto de control (contingencia).** Si alguna clase tiene un F1 fuera de bloque inferior a 0,5, o la GNN queda más de 2 puntos de F1 macro por debajo de la mejor línea base, **para y avísame**. Decidiremos si activar el plan de contingencia (más variantes de compilación para las clases pequeñas) antes de seguir.

### Comprobación

Informe de la búsqueda con el tiempo real consumido. **Sin test.**

---

## Fase 13. Ablaciones y modelo secuencial

### Tareas

1. **Seis ablaciones** sobre la mejor configuración, **sin volver a ajustar** sus hiperparámetros:
   1. sin ángulos;
   2. aristas solo hacia delante, y aristas sin dirección (dos variantes);
   3. sin rol de control o destino;
   4. F5 (grafo de cúbits) en lugar de F4;
   5. sin cabeza de familia (λ = 0);
   6. sin Jumping Knowledge.

   Cada una se mide (a) con validación cruzada de 5 bloques en `aleatorio` (1 semilla) y (b) en `por_tamano`, entrenando con su train y evaluando en su val, con 5 semillas.
2. **Modelo completo con 3 semillas por bloque** (cambio del 30-11-2026, tras medir el ruido de la GPU en la fase 12): el intento 19 es la semilla 1 de cada bloque y se entrenan 2 semillas más en cada bloque (10 ejecuciones). **Ruido de entrenamiento σ:** desviación típica dentro de cada bloque entre sus 3 semillas, combinada (*pooled*) sobre los 5 bloques: σ² = media de las 5 varianzas con n − 1 = 2 (10 grados de libertad).
3. **Regla de lectura de cada ablación (fijada el 30-11-2026, antes de ver ningún resultado).** En la validación cruzada:
   - Δ = media sobre los 5 bloques de (F1 macro de algoritmo de la ablación − media de las 3 semillas del completo en ese bloque).
   - SD(Δ) = σ · √((1 + 1/3) / 5).
   - |Δ| < 2 · SD(Δ): **«indistinguible del ruido de entrenamiento»**.
   - |Δ| ≥ 3 · SD(Δ): **«efecto»**.
   - 2 · SD(Δ) ≤ |Δ| < 3 · SD(Δ): **«dudosa»**. Se añaden 2 semillas por bloque a esa ablación y se recalcula con la media de sus 3 semillas: SD(Δ) = σ · √((1/3 + 1/3) / 5), con los mismos umbrales. Lo que salga se reporta tal cual (no hay una tercera ronda).
   En `por_tamano` (5 semillas por modelo): σ_pt = desviación típica combinada (*pooled*) de las 8 variantes (completo + 7 ablaciones), cada una con sus 5 semillas (32 grados de libertad); se reporta también la de cada variante y se marca la que supere 2·σ_pt. Δ = media de la ablación − media del completo; SD(Δ) = σ_pt·√(2/5); mismos umbrales, sin ronda extra.
   **Semillas:** 43 y 44 para el completo en la validación cruzada (la 42 es el intento 19), 42 para cada ablación en la validación cruzada, 43 y 44 para las extra de una «dudosa», y 42–46 en `por_tamano`. Compartir semillas empareja las comparaciones; SD(Δ) las trata como independientes, así que es conservadora. Todo en el rtx3050.
   **λ = 0** (sin cabeza de familia): su F1 de familia no se interpreta («—» en la tabla).
   Además, el bootstrap pareado por grupos (incertidumbre de los datos), como antes. La tabla lleva las dos cosas.
4. **Tabla de ablaciones:** diferencia de F1 macro respecto al modelo completo, con intervalos por bootstrap pareado por grupos y la lectura de la regla anterior. Es un análisis exploratorio.
5. **Red convolucional 1D sobre F6 (prioridad baja).** **Pregúntame antes de empezarla.**
   - Cada token se representa con el tipo de puerta, el seno y coseno del ángulo y el índice de cúbit normalizado.
   - Convoluciones 1D con dilatación, agregación global y las mismas dos cabezas.
   - Optuna con 50 intentos y validación cruzada. El recorte no puede actuar antes de terminar el primer bloque (regla para toda búsqueda futura; DECISIONES, 30-11-2026).

### Comprobación

Tabla de ablaciones en `results/ablaciones/RESUMEN.md`. **Sin test.**

> **Cómo se ejecutó.** Se usó la regla de ruido acordada: el completo con 3 semillas por bloque y cada ablación clasificada como efecto, ruido o dudosa con umbrales de 2 y 3 desviaciones. `por_tamano` se hizo con 5 semillas y σ combinada. Detalle en `docs/DECISIONES.md` y en `results/ablaciones/gnn_ablaciones/RESUMEN.md`. La red convolucional 1D no se hizo.

---

## Fase 14. Pre-registro

Redacta `docs/PLAN_ANALISIS.md`, **pero no crees la etiqueta**: lo revisaremos antes. Debe contener:

1. **Finalistas que irán a test:** el mejor clasificador de cada peldaño, la GNN y, si se hizo, la red convolucional 1D.
2. **Tres comparaciones principales**, con hipótesis direccionales:
   - GNN frente al mejor WL en `aleatorio`;
   - GNN frente al mejor WL en `por_tamano`;
   - GNN frente a E7 en `aleatorio`.

   Método: bootstrap pareado por grupos con 10 000 remuestreos, intervalo del 95 % de la diferencia de F1 macro y corrección de Holm sobre las tres. El resto de comparaciones se declara exploratorio.
3. **Métricas y desgloses** de todos los protocolos.
4. **Explicabilidad:**
   - Una tabla con el **bloque característico** de cada algoritmo con F7. Por ejemplo, en Grover el difusor y no el oráculo.
   - Una tabla con los **patrones de Leymann esperados** por algoritmo, basada en Shen et al. (arXiv:2501.15895), excluyendo la medición post-selectiva porque las medidas finales se eliminan.
   - Métricas (AUROC y precisión en los k primeros, con k = tamaño del bloque) y referencias (importancia aleatoria y regla «todas las CNOT»).
   - Umbral para definir las «puertas importantes» en la búsqueda de motivos.
5. **Desconocidos:**
   - Método principal: Mahalanobis con covarianza compartida sobre el vector resumen. Secundarios: probabilidad máxima y energía.
   - Umbral: el que acepta el 95 % de los conocidos de val con los modelos de `abierto`. Decide y justifica, antes de mirar ningún resultado, si los circuitos solo de familia (−1) cuentan como conocidos al calcularlo: no tienen media de clase propia en la cabeza de algoritmo, así que incluirlos sube el umbral. En la exportación provisional de la fase 11b sí cuentan (124 de 1737).
   - Parámetros de HDBSCAN fijados de antemano (por ejemplo, `min_cluster_size`).
   - Métricas: AUROC, falsos aceptados al 95 %, F1 de la clase desconocido, desglose por algoritmo, acierto de familia en `hhl` y `hrs_cumulative_multiplier`, y pureza de los grupos.
6. **Regla de cambios posteriores:** cualquier análisis tras la fase 17 se guarda en `results/posterior/` y se etiqueta como análisis posterior.
7. **Decisiones pendientes que el pre-registro debe fijar**, cada una justificada:
   - **Los circuitos −1** en el umbral de desconocidos (punto 5).
   - **Gradientes integrados:**
     - implementación: la propia, ya validada con tests, o Captum;
     - número de pasos;
     - error de completitud máximo admitido para la clase explicada.
   - **Cómo se combinan las 10 semillas en las comparaciones principales.** Por ejemplo, la media de las 10 diferencias de macro-F1 dentro de cada remuestreo del bootstrap (que estima el rendimiento de un modelo cualquiera), o un conjunto que promedie las probabilidades (que estima el del conjunto). Elige una y declara la otra como exploratoria.
   - **Cómo se informa el ruido de entrenamiento** (desviación entre semillas) junto a cada cifra.

Cuando lo aprobemos, crea la etiqueta `preregistro-v1`.

---

## Fase 15. Modelos finales

### Tareas

0. **Tarea previa: qué pasa si MLflow no responde** (añadida el 7-12-2026, tras la parada del 3-12 de la fase 13: 8,3 h sin entrenar con WSL encendido y el proceso siguiendo solo a las 08:28; causa probable, sin confirmar, MLflow inaccesible). Revisa `seguimiento/reintentos.py` y `seguimiento/registro.py`, y también los tiempos de espera del propio cliente de MLflow y del proxy gRPC de Optuna, para ver qué hace el entrenamiento cuando el servidor no responde. En concreto, si alguna llamada puede quedarse esperando sin límite: por ejemplo, una petición sin tiempo de espera o reintentos que vuelven a empezar. Si puede, propón cómo evitarlo antes de lanzar los modelos finales. **No cambies nada hasta que lo aprobemos.** *(Hecho el 7-12-2026: causa confirmada y cambios aprobados e implementados; ver `docs/DECISIONES.md`, fase 15.)*
1. **GNN:** la mejor configuración (intento 19), con 10 semillas **nuevas (100–109)** y sus 100 épocas. Orden: primero `abierto`, que la fase 16 necesita, y después `aleatorio`, `por_tamano`, `por_nivel` y `oraculos_no_vistos`. Antes de lanzar, aplica las precauciones del rtx3050 del «Estado actual».
   - `aleatorio`, `por_tamano`, `oraculos_no_vistos` y `por_nivel`: entrenamiento con train + val.
   - `abierto`: entrenamiento **solo con train**.
2. **Finalistas de la línea base:** entrenamiento con train + val en `aleatorio`, `por_tamano`, `oraculos_no_vistos` y `por_nivel`, con 10 semillas en los modelos con aleatoriedad.
3. **Guarda cada modelo** con sus pesos, su configuración, el commit de git y la versión del dataset en `results/modelos_finales/`, y regístralo en MLflow.
4. **No evalúes nada en test.** Solo registra métricas de entrenamiento como comprobación de sanidad.

---

## Fase 16. Puesta a punto en validación

Todo en esta fase se hace **sobre val del protocolo `abierto`**, con sus modelos (entrenados solo con train), siguiendo exactamente lo pre-registrado.

### Tareas

1. **Explicabilidad.**
   - Gradientes integrados con la implementación, el número de pasos y el error de completitud fijados en el pre-registro (atributos a cero como referencia), promediados sobre las 10 semillas.
   - GNNExplainer sobre 3 semillas.
   - Oclusión de bloques completos de F7.
   - Métricas frente a los bloques característicos y frente a las dos referencias.
   - Búsqueda de motivos: subgrafos conectados de puertas importantes, huella WL (tipo de puerta y ángulo discretizado), recuento por clase y dibujo en SVG de los 3 motivos más frecuentes de cada clase.
2. **Desconocidos.**
   - Medias por clase y covarianza compartida del vector resumen, calculadas con los datos de train.
   - Puntuaciones de Mahalanobis, probabilidad máxima y energía en los conocidos de val.
   - Umbral al 95 %.
   - **No mires ningún desconocido.**
3. **Salidas** en `results/dev/`.

---

## Fase 17. Evaluación final única

### Tareas

Implementa `qcclass evaluar-final`, que:

1. **Comprueba** que existe la etiqueta `preregistro-v1`, que la versión del dataset coincide y que están todos los modelos finales. Si falta algo, aborta.
2. **Evalúa en test** los finalistas en todos los protocolos, con todas las métricas, desgloses e intervalos.
3. **Calcula las tres comparaciones principales** con bootstrap pareado y corrección de Holm.
4. **En `abierto`:**
   - Detección de desconocidos sobre los 471 circuitos desconocidos que no son variantes `solo_evaluacion` (los 552 con ellas, en una tabla secundaria), con el umbral de la fase 16 (`docs/PLAN_ANALISIS.md`, sección 6).
   - Acierto de familia en `hhl` y `hrs_cumulative_multiplier`.
   - Agrupación con HDBSCAN y pureza.
5. **Explicabilidad sobre las 556 variantes etiquetadas de test**, con los modelos finales de `aleatorio`. Las métricas por bloque, solo sobre las 337 de las 7 clases con bloque característico (`docs/PLAN_ANALISIS.md`, sección 5.1).
6. **Registra** cada acceso, escribe `results/final/` (JSON, `RESUMEN.md` y figuras) y lo registra todo en MLflow.

Se ejecuta **una sola vez**. Lo que venga después es análisis posterior.

---

## Fase 18. Publicación y artefactos para el proyecto visual

### Tareas

1. **Paquetes de publicación.** Los prepara la IA; la subida la decido yo cuando sepa el formato final.
   - Código: `LICENSE` (MIT), `CITATION.cff` y una sección del README para reproducir todo desde cero. Etiqueta de *release*.
   - Dataset para Zenodo: circuitos canónicos (QPY y QASM), metadatos, particiones, bloques, etiquetas y `VERSION.json` en un archivo comprimido con su ficha de metadatos, incluida la atribución a MQT Bench y su licencia.
   - Modelos finales (pesos y configuraciones) y una exportación del resumen de MLflow en CSV.
2. **Antes de exportar, el esquema 0.2.0** con las peticiones acumuladas de QTaggerDemo (`docs/PETICIONES_CONTRATO.md` en ese repositorio):
   - `schema_version` con patrón, no con un valor fijo;
   - la semilla del circuito aleatorio como campo propio;
   - en los ejemplos de error, gradientes integrados también para la clase real, con 256 pasos;
   - el espacio de búsqueda y la configuración fija de la búsqueda;
   - un mismo grupo en sus 4 niveles;
   - las que se hayan añadido después.
3. **`qcclass exportar-demo` con los modelos finales**, siguiendo la última versión del esquema `esquema/demo/` de la fase 11b, que sustituye a la galería provisional. La galería definitiva sale **del test**, porque tras la fase 17 ya se puede usar: Grover pequeño como circuito principal, uno por familia, uno de los desconocidos y un error de la red, con los mismos criterios de legibilidad de la fase 11b (salvo el primero en el ejemplo de desconocido, que aquí sí debe ser uno de los algoritmos reservados). Las importancias son la media y la desviación sobre las 10 semillas, y los desconocidos usan el umbral de la fase 16. El archivo global va completo. Debe contener:
   - **Circuitos de ejemplo:** 2 de test por clase (incluido un error cuando exista) y 1 por cada algoritmo desconocido. Para cada uno:
     - QASM y dibujo en SVG;
     - lista de puertas con índice de nodo en F4, tipo, cúbits, columna en el dibujo, ángulo y bloque F7;
     - trazas completas del modelo, con una proyección PCA a 2D de los vectores de cada capa para animarla;
     - importancias por gradientes integrados (media y desviación sobre semillas) y oclusión por bloque;
     - distancias de Mahalanobis por clase y veredicto de desconocido.
   - **Arquitectura:** descripción por capa y ruta a los pesos.
   - **Vistas globales:** proyección UMAP 2D de los vectores resumen de test y desconocidos con sus etiquetas; curvas de entrenamiento; historial e importancias de Optuna; matrices de confusión; tabla de ablaciones.
4. **`codigo.json` final.** Regenera `qcclass exportar-codigo` sobre el código definitivo, actualiza todas las explicaciones `stale`, escribe las `missing` y deja `docs/FASES.yaml` completo. Enséñame los totales y una muestra de 20 explicaciones.
5. **`docs/GLOSARIO.md`:** déjalo creado con la lista de conceptos (métricas, validación cruzada, bootstrap, regularización, tasa de aprendizaje, coseno con calentamiento, lotes, precisión mixta, procesos de carga, paso de mensajes, GINE, GATv2, atención, Jumping Knowledge, nodo virtual, sobresuavizado, agregación global, WL, gradientes integrados, GNNExplainer, oclusión, Mahalanobis, energía, HDBSCAN, pureza, pre-registro y corrección de Holm). El contenido lo redactaremos aparte.

---

## Calendario orientativo de cómputo

| Fase | Equipo | Duración estimada |
|---|---|---|
| 9 | — | Implementación |
| 10 | M3 Pro | 3–6 h (18 estudios) |
| 11 | RTX 3050 | Minutos (comprobaciones) |
| 11b | M3 Pro (CPU) | 1–3 h, en paralelo a la fase 12 |
| 12 | RTX 3050 (+ M3 Pro) | ~25 h |
| 13 | RTX 3050 | ~29 h reales (95 ejecuciones) |
| 15 | RTX 3050 (GNN) y M3 Pro (línea base) | ~20–25 h de GNN (50 entrenamientos de unos 20–30 min) más unas horas de línea base |
| 16 | RTX 3050 | ~3–5 h |
| 17 | RTX 3050 | ~1–2 h |

Quedan unos dos días de máquina. Los entrenamientos largos se lanzan con los equipos enchufados y ventilados, preferiblemente de noche.

---

## Reglas generales

- Un commit por fase cuando pasen sus comprobaciones, y `docs/DECISIONES.md` actualizado en ese mismo commit.
- Toda ejecución registra en MLflow la versión del dataset, el commit, el equipo y la configuración.
- Nunca se usa `--evaluar-test` fuera de la fase 17.
- Las configuraciones de los experimentos van en `configs/experimentos/`, una por experimento. Nada de rutas ni hiperparámetros escritos a mano en el código.
- Sube a `main` al cerrar cada fase. No hagas `pull` en un equipo mientras entrena.
- No reutilices una ejecución seleccionada como muestra de una comparación.
- Explícame cada resultado y cada decisión en español, con claridad y con el porqué: lo quiero aprender, no solo aprobarlo.
- Si una decisión de este plan resulta imposible o claramente mejorable al ver la API real o los datos, **detente y pregúntame**.