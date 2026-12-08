# Equipos

Papel de cada equipo, rutas, red, configuración (`.env`), servidores y trabajos largos.
Documento vivo: se actualiza en cada fase. Las decisiones están en
[DECISIONES.md](DECISIONES.md).

## Resumen

| Equipo | Máquina | Papel | Repositorio | IP (red local) |
|---|---|---|---|---|
| `m3pro` | MacBook Pro M3 Pro, 18 GB | Desarrollo, línea base, WL, análisis; GNN en CPU si hace falta. Origen de los datos | `/Users/samuel/Developer/personal/QTagger` | 192.168.1.136 |
| `rtx3050` | Portátil Windows, RTX 3050 de 4 GB, WSL2 (Ubuntu, 11 GB) | Equipo principal de la GNN (búsqueda, ablaciones, modelos finales) | `/home/samue/QTagger` | por confirmar tras la reserva (era 192.168.1.140) |
| `m1pro` | MacBook Pro M1 Pro, 16 GB | Servidor de MLflow y del almacenamiento de Optuna | `/Users/samuel/Documents/QTagger` | 192.168.1.135 (desde el 2026-12-02; antes .142 y .133) |

- Código: se sincroniza con git (`git pull`; si cambia `requirements.lock`, `make install`).
- Datos: **no se regeneran**. Se copian desde el `m3pro` y se comprueban con
  `qcclass verificar` (huellas de `data/VERSION.json`, versión actual `dataset-v1.1`).
- MPS no se usa: en la medición resultó más lento que la CPU del M3 Pro.
- Estado (2026-11-24, fase 9): servidores en marcha en el `m1pro`; `ping`, `verificar` y la
  prueba de Optuna/MLflow correctos desde los tres equipos. Python 3.13.18 y las mismas
  versiones de librerías en `m3pro` y `rtx3050`.

## Red

| Servicio | Equipo | Puerto | URI de los clientes |
|---|---|---|---|
| MLflow (interfaz y API) | `m1pro` | 5050 | `http://192.168.1.135:5050` |
| Almacenamiento de Optuna (proxy gRPC) | `m1pro` | 13000 | `grpc://192.168.1.135:13000` |
| SSH (copia de datos con `rsync`) | `m3pro` | 22 | `samuel@192.168.1.136` |

- **IPs fijas.** Hay que reservar las tres IPs en el router (reserva DHCP por dirección MAC):
  el 2026-11-30 el router cambió la del `m1pro` (.133 → .142) y los clientes dejaron de
  verlo; el 2026-12-02 volvió a cambiar (.142 → .135) aunque estaba reservada. Causa: la MAC
  con la que el `m1pro` se conecta a la wifi es una **dirección privada** de macOS
  (`4e:c9:8c:…`, administrada localmente) y puede rotar, así que la reserva por MAC no la
  reconoce. Solución: en el `m1pro`, *Ajustes del Sistema → Wi‑Fi → Detalles de la red →
  Dirección Wi‑Fi privada: Desactivada* (o *Fija*), y reservar en el router la MAC que
  aparece entonces. Lo mismo en el `m3pro` si se conecta por wifi. Si cambian, solo hay que actualizar los `.env` (los del `m3pro` y el `rtx3050`; el
  del `m1pro` usa `127.0.0.1`). **Todo entrenamiento hace `qcclass ping` al arrancar** y se
  para si un servidor no responde.
- **Puerto 5050 y no 5000**: en macOS el 5000 lo ocupa el receptor de AirPlay.
- **Cortafuegos del `m1pro`.** Si el cortafuegos de macOS está activo, la primera vez que se
  arrancan los servidores pide permitir conexiones entrantes a `Python`: hay que aceptarlo
  (o añadir `/Users/samuel/Documents/QTagger/.venv/bin/python` en *Ajustes del Sistema →
  Red → Cortafuegos → Opciones*).
- **WSL2 en modo espejo.** En `C:\Users\<usuario>\.wslconfig`, sección `[wsl2]`:
  `networkingMode=mirrored` (así, con esa ortografía). El `rtx3050` solo es cliente: le basta
  con poder salir hacia el `m1pro` y el `m3pro`.
- **SSH en el `m3pro`** (para que los otros equipos copien los datos): *Ajustes del Sistema →
  General → Compartir → Sesión remota* activada para el usuario `samuel`.

## Configuración por equipo (`.env`)

Cada equipo tiene un `.env` en la raíz del repositorio. **No se versiona** (está en
`.gitignore`); `.env.example` es la plantilla. Las variables del entorno tienen prioridad
sobre el archivo. Si falta una variable o un servidor no responde, los comandos abortan con
un mensaje claro: nunca registran en local.

`m3pro` y `rtx3050` (clientes; cambia solo `QCCLASS_EQUIPO`):

```bash
QCCLASS_EQUIPO=m3pro            # o rtx3050
QCCLASS_MLFLOW_URI=http://192.168.1.135:5050
QCCLASS_OPTUNA_STORAGE=grpc://192.168.1.135:13000
```

`m1pro` (servidor y, para comprobarse a sí mismo, cliente):

```bash
QCCLASS_EQUIPO=m1pro
QCCLASS_SERVIDORES_DIR=/Users/samuel/qcclass_servidores   # bases de datos, artefactos, logs
QCCLASS_SERVIDORES_HOST=0.0.0.0
QCCLASS_MLFLOW_PUERTO=5050
QCCLASS_OPTUNA_PUERTO=13000
QCCLASS_MLFLOW_URI=http://127.0.0.1:5050
QCCLASS_OPTUNA_STORAGE=grpc://127.0.0.1:13000
```

Variables opcionales de cualquier cliente (valores por defecto entre paréntesis):

```bash
QCCLASS_PROCESOS_CARGA=4              # procesos de carga de datos de la GNN (4); 0 = ninguno
QCCLASS_NUCLEOS_LIBRES=0              # en CPU, núcleos que no usa el entrenamiento (0); m1pro: 2
QCCLASS_REINTENTO_ESPERA_INICIAL=1    # primera espera ante un corte del servidor, en s (1)
QCCLASS_REINTENTO_ESPERA_MAXIMA=60    # espera máxima entre dos intentos, en s (60)
QCCLASS_REINTENTO_TOTAL=600           # tiempo total de reintentos antes de fallar, en s (600)
```

Comprobación desde cualquier equipo: `qcclass ping` (o `make ping`); `ping` no reintenta.

### Cortes de los servidores

Todas las llamadas a MLflow y a Optuna se reintentan con espera exponencial (1, 2, 4… s,
hasta 60 s entre intentos y unos 10 minutos en total, contados con reloj real e incluida la
duración de cada llamada; desde la fase 15). Además, mientras se entrena la GNN:

- desde la fase 15 el entrenamiento **no espera a MLflow** ni al empezar ni al terminar. Lo
  que hay que registrar se guarda en una cola en disco (`<carpeta de la ejecución>/mlflow/`,
  con fsync) y se envía en cuanto el servidor responde. Al terminar se intenta enviar
  durante 2 min como mucho; si no responde, la cola se queda y el comando sigue con el
  siguiente modelo. Mientras no responde, el registro avisa con «MLflow sin responder desde
  HH:MM; N operaciones en cola»;
- `qcclass enviar-pendientes` envía todas las colas que haya bajo `results/` y falla si
  queda alguna. **Al cerrar cada fase debe acabar sin nada en cola** en cada equipo que haya
  entrenado;
- si una época tarda más de 30 min, la pila de cada hilo se escribe en el registro (cada
  30 min mientras dure), para saber dónde se ha quedado parado el proceso;
- los valores intermedios de Optuna se guardan en local y se envían después (mientras haya
  pendientes no se recorta el intento);
- al relanzar una búsqueda, los intentos que este equipo dejó a medias se marcan como
  fallidos y se vuelven a encolar con los mismos hiperparámetros (como mucho 3 veces
  seguidas): sus puntos de guardado se identifican por la huella de los hiperparámetros y
  el bloque, así que continúan desde la última época. El proxy gRPC de Optuna no tiene
  latido (*heartbeat*), por eso se hace al relanzar.

## Servidores (`m1pro`)

```bash
cd /Users/samuel/Documents/QTagger && source .venv/bin/activate
make servidores          # = qcclass servidores arrancar
make estado-servidores   # = qcclass servidores estado
make parar-servidores    # = qcclass servidores parar
```

- `arrancar` lanza dos procesos independientes de la terminal (se puede cerrar): el servidor de
  MLflow (base de datos SQLite y artefactos en `QCCLASS_SERVIDORES_DIR/mlflow/`, servidos por
  el propio servidor) y el proxy gRPC de Optuna (SQLite en `QCCLASS_SERVIDORES_DIR/optuna/`).
  Espera hasta que ambos responden. Si ya estaban en marcha, no los duplica.
- Interfaz de MLflow: <http://192.168.1.135:5050> desde cualquier equipo de la red.
- Logs: `QCCLASS_SERVIDORES_DIR/logs/{mlflow,optuna}.log`.
- Copia de seguridad: con los servidores parados, copiar `QCCLASS_SERVIDORES_DIR` entero.

### Evitar el reposo del `m1pro`

- `arrancar` lanza también `caffeinate -i -s -w <pid de MLflow>`: mientras viva MLflow, el Mac
  no entra en reposo por inactividad (y, con el cargador conectado, tampoco en reposo del
  sistema). Se apaga solo al parar los servidores.
- **Cerrar la tapa sí lo duerme** salvo en modo «tapa cerrada» (cargador, pantalla y teclado
  externos). Lo más sencillo: tapa abierta, cargador conectado y brillo al mínimo.
- Alternativa, si hace falta cerrar la tapa: `sudo pmset -a disablesleep 1` mientras duren
  los experimentos y `sudo pmset -a disablesleep 0` al terminar.

## Datos

El `m3pro` es el origen. Los otros equipos copian con `rsync` por SSH (solo transfiere lo que
cambia; hace falta la sesión remota del `m3pro`) y después comprueban con `qcclass verificar`.

`rtx3050` (todo menos `raw/` y `canonical/`, que solo hacen falta para regenerar), desde
`/home/samue/QTagger`:

```bash
rsync -av --exclude raw/ --exclude canonical/ --exclude logs/ \
  samuel@192.168.1.136:Developer/personal/QTagger/data/ data/
qcclass verificar
```

`m1pro` (desde la fase 12 también entrena en CPU, así que copia lo mismo que el `rtx3050`),
desde `/Users/samuel/Documents/QTagger`:

```bash
rsync -av --exclude raw/ --exclude canonical/ --exclude logs/ \
  samuel@192.168.1.136:Developer/personal/QTagger/data/ data/
qcclass verificar
```

Tras cada versión nueva del dataset basta con repetir las mismas órdenes.

## Trabajos largos en el `rtx3050` (tmux)

Los entrenamientos de las fases 12, 13 y 15 se lanzan dentro de `tmux`, para que sigan
corriendo aunque se cierre la terminal. Instalación única: `sudo apt install -y tmux`.

```bash
cd /home/samue/QTagger && source .venv/bin/activate
mkdir -p logs                    # ignorada por git
# lanzar (sesión <nombre>, salida también en logs/<nombre>.log)
tmux new-session -d -s <nombre> "source .venv/bin/activate && <comando> 2>&1 | tee -a logs/<nombre>.log"
tmux ls                          # sesiones en marcha
tmux attach -t <nombre>          # entrar; salir sin pararla: Ctrl-b y luego d
tail -f logs/<nombre>.log        # progreso sin entrar en la sesión
watch -n 30 nvidia-smi           # uso de GPU, memoria y temperatura
tmux kill-session -t <nombre>    # parar el trabajo
```

El progreso también se ve en MLflow (métricas por época) y, durante una búsqueda, en el
estudio de Optuna. Los entrenamientos guardan un punto en cada época: si se cortan, al
relanzar el mismo comando se reanudan desde el último.

Condiciones del portátil Windows durante un trabajo largo:

- Cargador conectado; en *Configuración → Sistema → Energía*, «Suspender» en «Nunca» con el
  cargador conectado, y en el Panel de control, al cerrar la tapa, «No hacer nada».
- **WSL no debe apagarse.** En la fase 12 se apagó dos veces con la búsqueda en marcha
  (25-11 a las 23:22 y 27-11 a las 08:30, con Windows encendido) y el `rtx3050` perdió
  ~17,7 h; la segunda vez dejó vacíos los dos últimos puntos de guardado. `.wslconfig`
  (`C:\Users\<usuario>\.wslconfig`), sección `[wsl2]`, además de `memory=11GB` y
  `networkingMode=mirrored`:

  ```ini
  vmIdleTimeout=-1
  instanceIdleTimeout=-1
  ```

  Se aplica con `wsl --shutdown` en PowerShell (**nunca con un trabajo en marcha**: lo mata).
  Comprobación: lanzar una sesión de prueba (`tmux new-session -d -s prueba "sleep 600"`),
  cerrar todas las terminales de Ubuntu, esperar dos minutos, abrir una nueva y ver que
  `tmux ls` sigue mostrando `prueba`. Mientras tanto, dejar una ventana de Ubuntu abierta.
- **Parada sin apagado (fase 13).** El 3-12, de 00:08 a 08:28, el `rtx3050` estuvo 8,3 h
  sin entrenar, con WSL y Windows encendidos todo el tiempo:
  - sin eventos de energía ni de la GPU;
  - un único arranque de WSL, del 2-12 a las 09:03 al 3-12 a las 22:55.

  A las 08:28 el proceso siguió solo. Causa, confirmada en la fase 15: el arranque de cada
  entrenamiento esperaba a MLflow, que no respondía, y el relanzador lo repetía en bucle.
  Desde la fase 15 los entrenamientos no esperan al servidor (ver «Cortes de los
  servidores»). Durante un trabajo largo sigue siendo útil comprobar de vez en cuando que
  `tail -f logs/<nombre>.log` avanza. Si el proceso muere, relanzar el mismo comando en
  tmux sigue desde el último punto de guardado.

- **Relanzador (desde la fase 15).** Repite el comando si falla, hasta 20 veces, con 5 min
  de espera, y escribe en el registro el código de salida (137: lo mató el sistema, por
  ejemplo por falta de memoria; 139: fallo de segmentación; 1: error de Python, con su
  traceback encima). Desde la fase 16, `qcclass` escribe además la pila de Python en el
  registro si muere por una señal fatal (`faulthandler`). Con `<sesion>`, `<comando>` y
  `<registro>` de cada fase:

  ```bash
  tmux new-session -d -s <sesion> 'cd ~/QTagger && source .venv/bin/activate && for i in $(seq 1 20); do <comando> >> logs/<registro>.log 2>&1 && break; echo "== fallo $i (salida $?), relanzo en 5 min ($(date))" >> logs/<registro>.log; sleep 300; done'
  ```

Los comandos concretos de cada fase se añaden aquí cuando existan.

## Trabajos por fase

- **Fase 10 (línea base, `m3pro`).** `qcclass linea-base` (18 estudios de Optuna, se reanuda
  relanzando el mismo comando). En el `m3pro`, con el cargador conectado:
  `caffeinate -i nohup .venv/bin/qcclass linea-base > logs/linea_base.log 2>&1 &` y progreso con
  `tail -f logs/linea_base.log` o en MLflow (experimento `linea_base_v1`).
- **Fase 11 (GNN, `rtx3050`).** Comprobaciones de minutos, en tmux:
  - `qcclass entrenar-gnn --bloque 0`: configuración de referencia
    (`configs/experimentos/gnn_referencia.yaml`, 100 épocas) en el bloque 0. Resultados en
    `results/gnn/gnn_referencia/<huella>/bloque_0/`; MLflow, experimento `gnn_fase11`.
  - `qcclass comprobar-precision-mixta`: la misma con y sin precisión mixta; escribe
    `results/gnn/precision_mixta.json`. Reutiliza el entrenamiento anterior si ya existe.
- **Fase 12 (búsqueda de la GNN, `rtx3050`).** Antes: `qcclass entrenar-gnn --experimento
  configs/experimentos/gnn_peor_caso.yaml` (y `…_gine.yaml`), memoria del peor caso; prueba
  de reintentos con `qcclass buscar-gnn --experimento configs/experimentos/gnn_prueba_reintentos.yaml`
  parando los servidores del `m1pro` a mitad. Búsqueda: `qcclass buscar-gnn` en tmux (sesión
  `fase12`), relanzable; progreso en `results/gnn/gnn_aleatorio_v1/estimacion.json`, en
  MLflow (experimento `gnn_aleatorio_v1`) y en el estudio de Optuna. Terminó el 28-11.
  Cierre: `qcclass informe-busqueda-gnn` (cualquier equipo con los datos y la línea base,
  normalmente el `m3pro`; solo lee Optuna y MLflow) escribe `results/busqueda_gnn/` y
  `results/medicion/tiempos_busqueda_gnn_<equipo>.json`. Comprobación del `fsync` en el
  `rtx3050`: `qcclass entrenar-gnn --experimento configs/experimentos/gnn_mejor.yaml
  --bloque 0` (el bloque 0 del intento 19 con el código nuevo, ~23 min; experimento de
  MLflow `gnn_mejor`). Medida del ruido de la GPU: el mismo comando tres veces, renombrando
  antes la carpeta anterior (`results/gnn/gnn_mejor/fe8bf6a513f51b4b/bloque_0_rep1`,
  `bloque_0_rep2` y `bloque_0` = repeticiones 1, 2 y 3, con sus predicciones); la tabla la
  añade `qcclass informe-busqueda-gnn --repeticiones gnn_mejor --bloque-repeticiones 0`
  (descarga las predicciones de MLflow).
- **Fase 13 (ablaciones, solo `rtx3050`).** Pruebas cortas:
  `qcclass ablaciones-gnn --prueba` (2 épocas de cada modelo en el bloque 0 y en
  `por_tamano`; experimento de MLflow `gnn_ablaciones_prueba`; tiempos y estimación en
  `results/ablaciones/gnn_ablaciones/prueba_tiempos.csv`). Fase completa:
  `qcclass ablaciones-gnn` (reanudable; experimento `gnn_ablaciones`; la primera vez calcula
  `n_nodos` de `data/graphs/cubits/indice.csv`). Tabla, en cualquier equipo:
  `qcclass informe-ablaciones-gnn` → `results/ablaciones/gnn_ablaciones/`.
- **Fase 11b (exportación provisional para QTaggerDemo, `m3pro`, en paralelo a la fase 12).**
  Sin `git pull` en el `rtx3050` ni en el `m1pro` mientras dure la búsqueda. Pasos:
  `qcclass entrenar-gnn --experimento configs/experimentos/demo_referencia.yaml --dispositivo
  cpu` (la referencia en el bloque 0, experimento de MLflow `demo_provisional`, ~21 min con 12
  hilos), `qcclass esquema-demo` (reescribe `esquema/demo/`) y `qcclass exportar-demo
  --provisional` (~30 s; escribe `exports/demo/provisional/`, no versionado).
- **Fase 15 (modelos finales).** Configuración en
  `configs/experimentos/modelos_finales.yaml`; resultados en `results/modelos_finales/` (la
  prueba, en `results/modelos_finales_prueba/`); MLflow, experimentos `modelos_finales` y
  `modelos_finales_prueba`. Los dos comandos son reanudables (relanzar se salta los modelos
  con `modelo.json`) y exigen un commit sin cambios, salvo con `--prueba`.
  - GNN, solo en el `rtx3050`: `qcclass modelos-finales --prueba` (2 épocas de la semilla
    100 en cada protocolo y estimación en `prueba_tiempos.csv`) y después, en tmux con el
    relanzador, `qcclass modelos-finales` (orden `abierto`, `aleatorio`, `por_tamano`,
    `por_nivel`, `oraculos_no_vistos`; 10 semillas de cada uno; registro en
    `logs/fase15.log`). Hecho el 7/8-12: 16,5 h, con un corte sin traceback a las 00:27
    del 8-12 que el relanzador recuperó (DECISIONES).
  - Línea base, solo en el `m3pro`: `caffeinate -i .venv/bin/qcclass
    modelos-finales-linea-base > logs/fase15_linea_base.log 2>&1` (~1 h; sin `caffeinate`
    el Mac se duerme y el trabajo se para, como en la prueba del 7-12). Hecho el 7-12: 35 min.
  - Cierre: `qcclass enviar-pendientes` en los dos equipos, sin nada en cola.
  - **Dónde están los modelos finales y sus copias** (no se versionan):
    - GNN (50 modelos): originales en `results/modelos_finales/gnn/` del `rtx3050`.
    - Línea base (12 carpetas, 84 archivos `.joblib`): originales en
      `results/modelos_finales/linea_base/` del `m3pro`.
    - Copia de cada modelo: artefactos de su ejecución de MLflow (experimento
      `modelos_finales`, en el `m1pro`): los pesos y su `modelo.json`. La GNN los sube al
      entrenar; la línea base, con `qcclass copias-modelos-finales --subir`.
    - Comprobación, en cada equipo sobre sus propios modelos: `qcclass
      copias-modelos-finales` descarga cada copia y compara su SHA-256 con el archivo local
      y con el de `modelo.json`. Falla si falta una copia o alguna no coincide, y nunca
      reemplaza una copia existente. Informe en `results/modelos_finales/copias_<equipo>.json`.
- **Fase 16 (puesta a punto en val de `abierto`, `rtx3050`).** Configuración en
  `configs/experimentos/puesta_a_punto.yaml` (todo fijado por el pre-registro); resultados en
  `results/dev/` (la prueba, en `results/dev_prueba/`); MLflow, experimento `puesta_a_punto`.
  Solo lee train y val de `abierto` y los 10 modelos finales de `abierto` (con su SHA-256).
  - Prueba: `qcclass puesta-a-punto --prueba` (semilla 100, las 2 variantes más grandes de
    cada clase; estimación en `prueba_tiempos.csv`).
  - Completo, en tmux con el relanzador: `qcclass puesta-a-punto` (registro en
    `logs/fase16.log`). Reanudable por semilla (`results/dev/semillas/s<semilla>/semilla.json`).
  - Antes de las semillas escribe `results/dev/comprobacion_detectores.csv` (enmienda 1 del
    pre-registro: qué patrones esperados entran en la comparación de 5.2).
  - Para con código 1 si más del 5 % de los circuitos falla el criterio de completitud
    (pre-registro, 5.3): entonces se pregunta antes de seguir.
- **GPU del `rtx3050` (una vez):** Panel de control de NVIDIA → *Administrar configuración
  3D* → *CUDA - Sysmem Fallback Policy* → **Prefer No Sysmem Fallback**. Sin esto, lo que no
  cabe en los 4 GB se desborda a la RAM sin error y va unas 50 veces más lento. Los comandos
  de entrenamiento ponen `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. `qcclass
  calibrar-gnn` mide la memoria por nodo y el tiempo por configuración y guarda
  `results/medicion/memoria_gnn_rtx3050.json`, con el que cada entrenamiento elige su
  microlote.
