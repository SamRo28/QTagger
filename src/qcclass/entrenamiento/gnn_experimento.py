"""GNN experiments of the phase 11: one block (``qcclass entrenar-gnn``) and the
mixed-precision check (``qcclass comprobar-precision-mixta``).

Results go to ``<resultados>/gnn/<nombre>/<fingerprint>/bloque_<k>/`` (see
:func:`~qcclass.entrenamiento.gnn.run_directory`), or ``.../<fingerprint>/<protocol>/`` for a
fixed-set protocol (``por_tamano``: train on train, evaluate on val; the protocol is part of
the fingerprint): checkpoints, ``resultado.json``,
``predicciones.parquet``, ``arquitectura.json`` and the local MLflow queue (``mlflow/``). The
MLflow run carries the provenance, the configuration and the metrics of every epoch; the
run continues after an interruption (same directory, same run).

Since phase 15 a training never waits for MLflow (:func:`train_with_run`): the run starts
with its queue on disk, every epoch tries to send it once, and at the end it is sent for at
most :data:`~qcclass.seguimiento.registro.CLOSE_DEADLINE` seconds; what is left stays queued
for ``qcclass enviar-pendientes``. Queues left by earlier runs under the same output folder
get one quick attempt when a run starts. If an epoch (or the end of the run) takes more than
:data:`EPOCH_WATCHDOG` seconds, the stack of every thread is written to stderr (the log),
so a process that hangs says where.
"""

import faulthandler
import io
import json
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from qcclass.circuitos import write_text_atomic
from qcclass.config import ConfigError, DatasetConfig, SplitsConfig, load_experiment_config
from qcclass.data.particiones import CV_PROTOCOL
from qcclass.entrenamiento.bloques import (
    CrossValidationPool,
    FoldTraining,
    fold_training,
    load_pool,
    load_split_fold,
)
from qcclass.entrenamiento.gnn import (
    ARCHITECTURE_FILE,
    DEFAULT_MIN_MICRO_NODES,
    PREDICTIONS_FILE,
    RESULT_FILE,
    BlockResult,
    TrainingSettings,
    resolve_training_device,
    run_directory,
    run_identity,
    train_block,
)
from qcclass.modelos.gnn import GNNConfig
from qcclass.modelos.memoria import initial_micro_nodes
from qcclass.seguimiento.entorno import int_setting
from qcclass.seguimiento.mlflow_cliente import flatten
from qcclass.seguimiento.procedencia import Provenance, start_provenance
from qcclass.seguimiento.registro import ResilientRun, send_pending

logger = logging.getLogger(__name__)

OUTPUT_DIR = "gnn"
WORKERS_VAR = "QCCLASS_PROCESOS_CARGA"
DEFAULT_WORKERS = 4
REQUIRED = ("nombre", "experimento_mlflow", "semilla", "modelo", "entrenamiento")
AMP_REPORT = "precision_mixta.json"
CUDA_ALLOCATOR = "expandable_segments:True"
FREE_CORES_VAR = "QCCLASS_NUCLEOS_LIBRES"
EPOCH_WATCHDOG = 30 * 60  # seconds: dump every stack if an epoch takes longer


@dataclass(frozen=True)
class GNNExperiment:
    """Parsed GNN experiment configuration."""

    name: str
    mlflow_experiment: str
    seed: int
    model: dict[str, Any]
    training: TrainingSettings
    amp_check_block: int
    amp_tolerance: float
    raw: dict[str, Any]
    min_micro_nodes: int = DEFAULT_MIN_MICRO_NODES


def load_gnn_experiment(path: Path | str) -> GNNExperiment:
    """Load a GNN experiment configuration.

    Raises:
        ConfigError: if a key is missing or a value is invalid.
    """
    data = load_experiment_config(path, REQUIRED)
    try:
        training = TrainingSettings.from_mapping(dict(data["entrenamiento"]))
        model = dict(data["modelo"])
        GNNConfig.from_mapping(model, node_dim=1, edge_dim=1, num_classes=2, num_families=2)
        check = data.get("comprobacion_precision_mixta") or {}
        return GNNExperiment(
            name=str(data["nombre"]),
            mlflow_experiment=str(data["experimento_mlflow"]),
            seed=int(data["semilla"]),
            model=model,
            training=training,
            amp_check_block=int(check.get("bloque", 0)),
            amp_tolerance=float(check.get("tolerancia_f1", 0.01)),
            raw=data,
            min_micro_nodes=min_micro_nodes(data),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{Path(path).name}: {exc}") from exc


def min_micro_nodes(data: dict[str, Any]) -> int:
    """``memoria.microlote_minimo`` of a configuration (default 20 000)."""
    return int((data.get("memoria") or {}).get("microlote_minimo", DEFAULT_MIN_MICRO_NODES))


def cuda_allocator_environment() -> None:
    """Expandable segments for PyTorch's CUDA allocator (less fragmentation with batches of
    different sizes); set before CUDA is used, unless already configured."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", CUDA_ALLOCATOR)


def configure_cpu_threads(device: str) -> int | None:
    """On CPU, leave ``QCCLASS_NUCLEOS_LIBRES`` cores free (for the servers on the m1pro):
    ``torch.set_num_threads(cores - free)``. Returns the threads set (``None`` on GPU)."""
    if device != "cpu":
        return None
    free = int_setting(FREE_CORES_VAR, 0)
    threads = max(1, (os.cpu_count() or 1) - free)
    torch.set_num_threads(threads)
    logger.info("CPU training with %d threads (%d cores left free)", threads, free)
    return threads


def loading_workers() -> int:
    """Data-loading processes of this machine (``QCCLASS_PROCESOS_CARGA``, default 4)."""
    return int_setting(WORKERS_VAR, DEFAULT_WORKERS)


class EpochWatchdog:
    """Write the stack of every thread to stderr if no epoch ends within ``seconds`` (again
    every ``seconds`` while it lasts). Call it after every epoch (``on_epoch``) to re-arm."""

    def __init__(self, seconds: float = EPOCH_WATCHDOG) -> None:
        self.seconds = seconds
        self.armed = False

    def _arm(self) -> None:
        try:
            faulthandler.dump_traceback_later(self.seconds, repeat=True, file=sys.stderr)
            self.armed = True
        except (ValueError, io.UnsupportedOperation, AttributeError):  # no real stderr
            logger.debug("stderr has no file descriptor: no epoch watchdog")

    def __enter__(self) -> "EpochWatchdog":
        self._arm()
        return self

    def __call__(self, epoch: int, metrics: dict[str, float]) -> None:
        if self.armed:
            self._arm()

    def __exit__(self, *exc: object) -> None:
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
            self.armed = False


@dataclass(frozen=True)
class RunSetup:
    """What :func:`train_with_run` needs besides the data: settings, device and provenance."""

    training: TrainingSettings
    seed: int
    device: str
    threads: int | None
    provenance: Provenance
    workers: int
    micro: int | None
    params: dict[str, Any]


def run_setup(
    config: DatasetConfig,
    experiment: GNNExperiment,
    *,
    device: str,
    training: TrainingSettings | None,
    workers: int | None,
    seed: int | None,
    provenance_name: str | None = None,
) -> RunSetup:
    """Resolve the device, CPU threads, provenance (checks the dataset), loading workers,
    initial micro-batch and the identity parameters of a run."""
    training = training or experiment.training
    seed = experiment.seed if seed is None else int(seed)
    device = resolve_training_device(device)
    threads = configure_cpu_threads(device)
    provenance = start_provenance(config, provenance_name or experiment.name, device=device)
    workers = loading_workers() if workers is None else workers
    micro = initial_micro_nodes(
        config.rutas.resultados,
        provenance.machine,
        experiment.model,
        training.presupuesto_nodos,
        experiment.min_micro_nodes,
        device,
    )
    params = run_identity(experiment.model, training, seed, device=device, micro_nodes=micro)
    return RunSetup(training, seed, device, threads, provenance, workers, micro, params)


def train_with_run(
    config: DatasetConfig,
    experiment: GNNExperiment,
    setup: RunSetup,
    pool: CrossValidationPool,
    fold: FoldTraining,
    *,
    directory: Path,
    run_name: str,
    mlflow_experiment: str,
    tags: dict[str, str],
    run_params: dict[str, Any],
    pending_root: Path,
    max_batches: int | None = None,
    after_training: Callable[[BlockResult], list[Path]] | None = None,
) -> BlockResult:
    """Train ``fold`` in ``directory`` with an MLflow run that never waits for the server
    (module docstring). ``after_training`` may write more files; they are logged too."""
    directory.mkdir(parents=True, exist_ok=True)
    send_pending(pending_root, block=False)
    amp = setup.training.precision_mixta and setup.device == "cuda"
    run = ResilientRun(
        experiment=mlflow_experiment,
        run_name=run_name,
        tags={**setup.provenance.tags, **tags},
        spool=directory / "mlflow",
    )
    if run.fresh:
        run.log_params(
            flatten(
                {
                    **setup.params,
                    **run_params,
                    "dispositivo": setup.device,
                    "precision_mixta": amp,
                    "procesos_carga": setup.workers,
                    "hilos_cpu": setup.threads or "",
                    "microlote_inicial": setup.micro or "lote",
                    "asignador_cuda": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
                }
            )
        )
        run.log_dict(experiment.raw, "configuracion.json")
        run.log_dict(setup.provenance.machine_description, "equipo.json")
    run.flush(block=False)
    with EpochWatchdog() as watchdog:
        try:
            result = train_block(
                pool=pool,
                fold=fold,
                graphs_dir=config.rutas.graphs,
                model_settings=experiment.model,
                training=setup.training,
                seed=setup.seed,
                device=setup.device,
                directory=directory,
                workers=setup.workers,
                run=run,
                on_epoch=watchdog,
                max_batches=max_batches,
                micro_nodes=setup.micro,
                min_micro_nodes=experiment.min_micro_nodes,
            )
            extra = after_training(result) if after_training is not None else []
        except BaseException:
            run.close("FAILED")
            raise
        run.log_metrics(
            {
                "final_f1_macro_algoritmo": result.f1_macro_algoritmo,
                "final_f1_macro_familia": result.f1_macro_familia,
                "segundos_totales": result.seconds,
            }
        )
        for path in (
            *(directory / name for name in (RESULT_FILE, ARCHITECTURE_FILE, PREDICTIONS_FILE)),
            *extra,
        ):
            run.log_artifact(path)
        run.close("FINISHED")
    return result


def train_one_block(
    config: DatasetConfig,
    splits: SplitsConfig,
    experiment: GNNExperiment,
    *,
    block: int,
    device: str = "auto",
    training: TrainingSettings | None = None,
    workers: int | None = None,
    max_batches: int | None = None,
    protocol: str = CV_PROTOCOL,
    seed: int | None = None,
    tags: dict[str, str] | None = None,
) -> BlockResult:
    """Train ``experiment`` on one block (or on a fixed-set ``protocol``, ``block`` 0) with an
    MLflow run (see the module docstring). ``seed`` replaces the experiment seed; ``tags``
    are added to the run."""
    setup = run_setup(
        config, experiment, device=device, training=training, workers=workers, seed=seed
    )
    if protocol == CV_PROTOCOL:
        pool = load_pool(config, splits, experiment.name)
        if not 0 <= block < pool.n_blocks:
            raise ValueError(f"block must be in 0..{pool.n_blocks - 1}")
        fold = fold_training(pool, block, splits)
    else:
        if block != 0:
            raise ValueError(f"{protocol} has a single train/val fold: block must be 0")
        pool, fold = load_split_fold(config, splits, protocol, experiment.name)
    params = setup.params
    if protocol != CV_PROTOCOL:
        params = {**params, "protocolo": protocol}
        setup = replace(setup, params=params)
    output = config.rutas.resultados / OUTPUT_DIR / experiment.name
    directory = run_directory(config.rutas.resultados / OUTPUT_DIR, experiment.name, params, block)
    if protocol != CV_PROTOCOL:
        directory = directory.with_name(protocol)
    part = f"bloque{block}" if protocol == CV_PROTOCOL else protocol
    amp = setup.training.precision_mixta and setup.device == "cuda"
    return train_with_run(
        config,
        experiment,
        setup,
        pool,
        fold,
        directory=directory,
        run_name=f"{experiment.name}.{part}.s{setup.seed}{'' if amp else '.fp32'}",
        mlflow_experiment=experiment.mlflow_experiment,
        tags={
            "bloque": str(block),
            "protocolo": protocol,
            "semilla": str(setup.seed),
            "huella": directory.parent.name,
            **(tags or {}),
        },
        run_params={"bloque": block, "protocolo": protocol},
        pending_root=output,
        max_batches=max_batches,
    )


def check_mixed_precision(
    config: DatasetConfig,
    splits: SplitsConfig,
    experiment: GNNExperiment,
    *,
    device: str = "auto",
    workers: int | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train the reference block with and without mixed precision and compare (plan,
    phase 11 task 5); writes ``<resultados>/gnn/precision_mixta.json``.

    Raises:
        ValueError: if the device is not CUDA (mixed precision only exists there).
    """
    if resolve_training_device(device) != "cuda":
        raise ValueError("the mixed-precision check needs CUDA")
    block = experiment.amp_check_block
    runs = {}
    for amp in (True, False):
        training = replace(experiment.training, precision_mixta=amp)
        result = train_one_block(
            config,
            splits,
            experiment,
            block=block,
            device="cuda",
            training=training,
            workers=workers,
            max_batches=max_batches,
        )
        epochs = [h["segundos_epoca"] for h in result.history]
        runs["con" if amp else "sin"] = {
            "f1_macro_algoritmo": result.f1_macro_algoritmo,
            "f1_macro_familia": result.f1_macro_familia,
            "segundos_epoca_mediana": sorted(epochs)[len(epochs) // 2],
            "memoria_gpu_mb_max": max(h.get("memoria_gpu_mb", 0) for h in result.history),
            "directorio": str(result.directory),
        }
    difference = runs["con"]["f1_macro_algoritmo"] - runs["sin"]["f1_macro_algoritmo"]
    report = {
        "bloque": block,
        "tolerancia_f1": experiment.amp_tolerance,
        "diferencia_f1_macro_algoritmo": difference,
        "mantener_precision_mixta": abs(difference) <= experiment.amp_tolerance,
        **runs,
    }
    path = config.rutas.resultados / OUTPUT_DIR / AMP_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(json.dumps(report, indent=2, ensure_ascii=False) + "\n", path)
    logger.info("mixed precision: F1 difference %.4f (%s)", difference, path)
    return report


__all__ = [
    "AMP_REPORT",
    "OUTPUT_DIR",
    "GNNExperiment",
    "check_mixed_precision",
    "load_gnn_experiment",
    "loading_workers",
    "train_one_block",
]
