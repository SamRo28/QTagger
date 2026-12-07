"""Final models of the phase 15 (``qcclass modelos-finales``): the GNN of trial 19 with the
seeds of the pre-registration, trained once per protocol; never the test set.

* **Protocols and data.** ``abierto`` trains on train only and keeps val as its held-out part
  (the phase 16 needs it: unknown threshold, explainability); every other protocol trains on
  train + val (:func:`~qcclass.entrenamiento.bloques.load_final_fold`), and its "held-out"
  rows are the training rows, so the F1 it reports is a training F1 (sanity check). The
  train + val models evaluate only after the last epoch (an evaluation every 10 epochs on the
  training rows would add time and say nothing).
* **Order.** Protocol by protocol, every seed of one protocol before the next (``abierto``
  first: the phase 16 starts with it).
* **Files.** ``<resultados>/modelos_finales/gnn/<protocol>/s<seed>/``: the checkpoints, the
  files of every training run (``resultado.json``, ``predicciones.parquet``,
  ``arquitectura.json``), ``modelo.pt`` (the weights of the last epoch) and ``modelo.json``
  (configuration, input sizes, class names, git commit, dataset version, fingerprint, SHA-256
  of the weights and the sanity F1). ``modelo.json`` is written last: with it the run is
  done and a relaunch skips it (a different fingerprint stops the command instead).
* **MLflow.** One run per protocol and seed in ``experimento_mlflow``, with the weights and
  ``modelo.json`` as artifacts; it never waits for the server
  (:func:`~qcclass.entrenamiento.gnn_experimento.train_with_run`).
* **Clean code.** The final models are trained from a commit without uncommitted changes to
  versioned files (``git_sucio`` false); the probe does not need it.
* **Probe** (``--prueba``): ``prueba.epocas`` epochs of ``prueba.semillas`` on every protocol,
  in ``<resultados>/modelos_finales_prueba/`` and the MLflow experiment of ``prueba``, and
  the time estimate of the whole phase (``prueba_tiempos.csv``) from the seconds of the last
  probe epoch.

The configuration (``configs/experimentos/modelos_finales.yaml``) also holds the baseline
part, trained by :mod:`qcclass.lineabase.finales`.
"""

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from qcclass.circuitos import write_text_durable
from qcclass.config import ConfigError, DatasetConfig, SplitsConfig, load_experiment_config
from qcclass.data.particiones import BUILDERS
from qcclass.entrenamiento.bloques import (
    CrossValidationPool,
    FoldTraining,
    load_final_fold,
    load_split_fold,
)
from qcclass.entrenamiento.gnn import (
    CHECKPOINT_DIR,
    BlockResult,
    hyperparameter_fingerprint,
)
from qcclass.entrenamiento.gnn_experimento import (
    GNNExperiment,
    RunSetup,
    load_gnn_experiment,
    run_setup,
    train_with_run,
)
from qcclass.entrenamiento.puntos_guardado import CheckpointManager
from qcclass.modelos.aristas import graph_input
from qcclass.seguimiento.mlflow_cliente import git_state

logger = logging.getLogger(__name__)

OUTPUT_DIR = "modelos_finales"
PROBE_DIR = "modelos_finales_prueba"
GNN_DIR = "gnn"
BASELINE_DIR = "linea_base"
MODEL_FILE = "modelo.pt"
MODEL_INFO = "modelo.json"
TIMES_FILE = "prueba_tiempos.csv"
REQUIRED = ("nombre", "experimento_mlflow", "gnn", "linea_base", "prueba")


class DirtyWorkingTreeError(RuntimeError):
    """Versioned files have uncommitted changes: final models need a clean commit."""


@dataclass(frozen=True)
class ProbeSettings:
    """``prueba`` of the configuration."""

    mlflow_experiment: str
    epochs: int
    seeds: tuple[int, ...]
    baseline_protocols: tuple[str, ...]
    baseline_seeds: tuple[int, ...]


@dataclass(frozen=True)
class FinalModelsConfig:
    """Parsed ``modelos_finales.yaml``."""

    name: str
    mlflow_experiment: str
    gnn_config: Path
    gnn_seeds: tuple[int, ...]
    gnn_protocols: tuple[str, ...]
    train_only: tuple[str, ...]
    baseline_config: Path
    baseline_studies: dict[str, str]
    baseline_seeds: tuple[int, ...]
    baseline_protocols: tuple[str, ...]
    deterministic: tuple[str, ...]
    probe: ProbeSettings
    raw: dict[str, Any]


def _protocols(values: Any, ctx: str) -> tuple[str, ...]:
    protocols = tuple(str(v) for v in values)
    if unknown := sorted(set(protocols) - set(BUILDERS)):
        raise ValueError(f"{ctx}: unknown protocols {unknown}")
    if len(set(protocols)) != len(protocols):
        raise ValueError(f"{ctx}: repeated protocols")
    return protocols


def _seeds(values: Any, ctx: str) -> tuple[int, ...]:
    seeds = tuple(int(v) for v in values)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{ctx}: seeds must be a non-empty list without repetitions")
    return seeds


def load_final_config(path: Path | str, root: Path) -> FinalModelsConfig:
    """Load the final-models configuration; relative paths are relative to ``root``.

    Raises:
        ConfigError: if a key is missing or a value is invalid.
    """
    data = load_experiment_config(path, REQUIRED)
    try:
        gnn, baseline, probe = dict(data["gnn"]), dict(data["linea_base"]), dict(data["prueba"])
        gnn_protocols = _protocols(gnn["protocolos"], "gnn.protocolos")
        train_only = _protocols(gnn.get("solo_train", []), "gnn.solo_train")
        if missing := sorted(set(train_only) - set(gnn_protocols)):
            raise ValueError(f"gnn.solo_train: {missing} are not in gnn.protocolos")
        studies = {str(k): str(v) for k, v in dict(baseline["estudios"]).items()}
        deterministic = tuple(str(v) for v in baseline.get("comprobar_determinismo", []))
        if unknown := sorted(set(deterministic) - set(studies)):
            raise ValueError(f"linea_base.comprobar_determinismo: unknown rungs {unknown}")
        baseline_protocols = _protocols(baseline["protocolos"], "linea_base.protocolos")
        settings = FinalModelsConfig(
            name=str(data["nombre"]),
            mlflow_experiment=str(data["experimento_mlflow"]),
            gnn_config=Path(root) / str(gnn["configuracion"]),
            gnn_seeds=_seeds(gnn["semillas"], "gnn.semillas"),
            gnn_protocols=gnn_protocols,
            train_only=train_only,
            baseline_config=Path(root) / str(baseline["configuracion"]),
            baseline_studies=studies,
            baseline_seeds=_seeds(baseline["semillas"], "linea_base.semillas"),
            baseline_protocols=baseline_protocols,
            deterministic=deterministic,
            probe=ProbeSettings(
                mlflow_experiment=str(probe["experimento_mlflow"]),
                epochs=int(probe["epocas"]),
                seeds=_seeds(probe["semillas"], "prueba.semillas"),
                baseline_protocols=_protocols(
                    probe["protocolos_linea_base"], "prueba.protocolos_linea_base"
                ),
                baseline_seeds=_seeds(probe["semillas_linea_base"], "prueba.semillas_linea_base"),
            ),
            raw=data,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{Path(path).name}: {exc}") from exc
    if settings.probe.epochs < 1:
        raise ConfigError(f"{Path(path).name}: prueba.epocas must be positive")
    return settings


def output_root(config: DatasetConfig, probe: bool) -> Path:
    """``<resultados>/modelos_finales`` (``modelos_finales_prueba`` for the probe)."""
    return config.rutas.resultados / (PROBE_DIR if probe else OUTPUT_DIR)


def gnn_directory(root: Path, protocol: str, seed: int) -> Path:
    """``<root>/gnn/<protocol>/s<seed>``."""
    return Path(root) / GNN_DIR / protocol / f"s{seed}"


def final_fold(
    config: DatasetConfig, splits: SplitsConfig, protocol: str, train_only: bool, experiment: str
) -> tuple[CrossValidationPool, FoldTraining]:
    """Training rows of a final model: train only (val held out) or train + val."""
    if train_only:
        return load_split_fold(config, splits, protocol, experiment)
    return load_final_fold(config, splits, protocol, experiment)


def require_clean_tree(root: Path) -> dict[str, str]:
    """Git state of ``root``; raises if versioned files have uncommitted changes.

    Raises:
        DirtyWorkingTreeError: with uncommitted changes (or outside a git repository).
    """
    state = git_state(root)
    if not state["git_commit"]:
        raise DirtyWorkingTreeError(f"{root} is not a git repository")
    if state["git_sucio"] == "True":
        raise DirtyWorkingTreeError(
            "versioned files have uncommitted changes: final models are trained from a "
            "clean commit (git status; --prueba does not need it)"
        )
    return state


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_torch_durable(content: Any, path: Path) -> None:
    """``torch.save`` to a temporary file, fsync, rename (as the checkpoints)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        torch.save(content, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _gnn_info(
    experiment: GNNExperiment,
    setup: RunSetup,
    pool: CrossValidationPool,
    fold: FoldTraining,
    result: BlockResult,
    *,
    protocol: str,
    train_only: bool,
    fingerprint: str,
    weights: Path,
) -> dict[str, Any]:
    inputs = graph_input(setup.training.grafo, setup.training.variante_aristas)
    tags = setup.provenance.tags
    return {
        "modelo": "gnn",
        "protocolo": protocol,
        "entrenamiento_con": "train" if train_only else "train+val",
        "semilla": setup.seed,
        "huella": fingerprint,
        "identidad": setup.params,
        "configuracion_modelo": experiment.model,
        "configuracion_entrenamiento": setup.training.as_dict(),
        "dimensiones": {
            "node_dim": inputs.node_dim,
            "edge_dim": inputs.edge_dim,
            "num_classes": len(pool.class_names("algoritmo")),
            "num_families": len(pool.class_names("familia")),
        },
        "clases": list(pool.class_names("algoritmo")),
        "familias": list(pool.class_names("familia")),
        "circuitos_entrenamiento": int(len(fold.train_index)),
        "grupos_entrenamiento": int(pool.rows.iloc[fold.train_index]["group_id"].nunique()),
        "comprobacion": {
            "conjunto": "val" if train_only else "entrenamiento",
            "f1_macro_algoritmo": result.f1_macro_algoritmo,
            "f1_macro_familia": result.f1_macro_familia,
        },
        "segundos": result.seconds,
        "pesos": {"archivo": weights.name, "sha256": sha256(weights)},
        "git_commit": tags.get("git_commit", ""),
        "git_sucio": tags.get("git_sucio", ""),
        "version_dataset": tags.get("version_dataset", ""),
        "huella_dataset": tags.get("huella_dataset", ""),
        "equipo": setup.provenance.machine,
        "procedencia": tags,
    }


def train_final_gnn(
    config: DatasetConfig,
    splits: SplitsConfig,
    final: FinalModelsConfig,
    *,
    device: str = "auto",
    workers: int | None = None,
    max_batches: int | None = None,
    probe: bool = False,
) -> list[dict[str, Any]]:
    """Train every GNN final model (or the probe); returns one summary row per run."""
    if not probe:
        require_clean_tree(config.rutas.raiz)
    experiment = load_gnn_experiment(final.gnn_config)
    root = output_root(config, probe)
    seeds = final.probe.seeds if probe else final.gnn_seeds
    mlflow_experiment = final.probe.mlflow_experiment if probe else final.mlflow_experiment
    rows = []
    for protocol in final.gnn_protocols:
        train_only = protocol in final.train_only
        training = experiment.training
        if probe:
            training = replace(training, epocas=final.probe.epochs)
        if not train_only:
            training = replace(training, evaluar_cada=training.epocas)
        pool, fold = final_fold(config, splits, protocol, train_only, final.name)
        for seed in seeds:
            rows.append(
                _train_one(
                    config,
                    experiment,
                    pool,
                    fold,
                    protocol=protocol,
                    train_only=train_only,
                    training=training,
                    seed=seed,
                    root=root,
                    mlflow_experiment=mlflow_experiment,
                    name=final.name,
                    device=device,
                    workers=workers,
                    max_batches=max_batches,
                )
            )
    if probe:
        estimate = probe_estimate(rows, experiment, len(final.gnn_seeds))
        if len(estimate):  # a relaunch that reuses every probe run keeps the estimate
            root.mkdir(parents=True, exist_ok=True)
            estimate.to_csv(root / TIMES_FILE, index=False)
    return rows


def _train_one(
    config: DatasetConfig,
    experiment: GNNExperiment,
    pool: CrossValidationPool,
    fold: FoldTraining,
    *,
    protocol: str,
    train_only: bool,
    training: Any,
    seed: int,
    root: Path,
    mlflow_experiment: str,
    name: str,
    device: str,
    workers: int | None,
    max_batches: int | None,
) -> dict[str, Any]:
    setup = run_setup(
        config,
        experiment,
        device=device,
        training=training,
        workers=workers,
        seed=seed,
        provenance_name=name,
    )
    fingerprint = hyperparameter_fingerprint(setup.params)
    directory = gnn_directory(root, protocol, seed)
    info_path = directory / MODEL_INFO
    if info_path.is_file():
        stored = json.loads(info_path.read_text(encoding="utf-8"))
        if stored.get("huella") != fingerprint:
            raise ValueError(
                f"{directory} holds a model with fingerprint {stored.get('huella')}, not "
                f"{fingerprint} (other code or settings): it is never replaced silently; "
                "move the folder away to train it again"
            )
        logger.info("%s seed %d: already trained (%s)", protocol, seed, directory)
        return {**_row(stored), "reutilizado": True}

    def after_training(result: BlockResult) -> list[Path]:
        loaded = CheckpointManager(directory / CHECKPOINT_DIR).load_latest(
            map_location="cpu", restore_rng=False
        )
        if loaded is None or loaded[0] != setup.training.epocas:
            raise RuntimeError(f"{directory}: the last checkpoint is not the last epoch")
        weights = directory / MODEL_FILE
        save_torch_durable({"modelo": loaded[1]["modelo"]}, weights)
        info = _gnn_info(
            experiment,
            setup,
            pool,
            fold,
            result,
            protocol=protocol,
            train_only=train_only,
            fingerprint=fingerprint,
            weights=weights,
        )
        write_text_durable(json.dumps(info, indent=2, ensure_ascii=False) + "\n", info_path)
        return [weights, info_path]

    amp = setup.training.precision_mixta and setup.device == "cuda"
    result = train_with_run(
        config,
        experiment,
        setup,
        pool,
        fold,
        directory=directory,
        run_name=f"{name}.gnn.{protocol}.s{seed}{'' if amp else '.fp32'}",
        mlflow_experiment=mlflow_experiment,
        tags={
            "modelo": "gnn",
            "protocolo": protocol,
            "semilla": str(seed),
            "huella": fingerprint,
            "entrenamiento_con": "train" if train_only else "train+val",
        },
        run_params={"protocolo": protocol, "solo_train": train_only},
        pending_root=root,
        max_batches=max_batches,
        after_training=after_training,
    )
    stored = json.loads(info_path.read_text(encoding="utf-8"))
    return {**_row(stored), "reutilizado": False, "historial": result.history}


def _row(info: dict[str, Any]) -> dict[str, Any]:
    check = info["comprobacion"]
    return {
        "protocolo": info["protocolo"],
        "semilla": info["semilla"],
        "conjunto_comprobacion": check["conjunto"],
        "f1_macro_algoritmo": check["f1_macro_algoritmo"],
        "f1_macro_familia": check["f1_macro_familia"],
        "segundos": info["segundos"],
    }


def probe_estimate(
    rows: list[dict[str, Any]], experiment: GNNExperiment, seeds: int
) -> pd.DataFrame:
    """Hours of every protocol from its probe runs: the training seconds of the last probe
    epoch x the full epochs, plus its evaluation seconds x the evaluations of a full run, x
    ``seeds``. A reused probe run has no history and is left out."""
    epochs = experiment.training.epocas
    table = []
    for row in rows:
        history = row.get("historial")
        if not history:
            continue
        last = history[-1]
        evaluations = (
            math.ceil(epochs / experiment.training.evaluar_cada)
            if row["conjunto_comprobacion"] == "val"
            else 1
        )
        per_seed = epochs * last["segundos_entrenamiento"] + evaluations * last.get(
            "segundos_evaluacion", 0.0
        )
        table.append(
            {
                "protocolo": row["protocolo"],
                "segundos_epoca": round(last["segundos_entrenamiento"], 2),
                "segundos_evaluacion": round(last.get("segundos_evaluacion", 0.0), 2),
                "evaluaciones": evaluations,
                "minutos_por_semilla": round(per_seed / 60, 1),
                "semillas": seeds,
                "horas": round(seeds * per_seed / 3600, 2),
            }
        )
    return pd.DataFrame(table)


__all__ = [
    "BASELINE_DIR",
    "MODEL_FILE",
    "MODEL_INFO",
    "OUTPUT_DIR",
    "PROBE_DIR",
    "TIMES_FILE",
    "DirtyWorkingTreeError",
    "FinalModelsConfig",
    "final_fold",
    "gnn_directory",
    "load_final_config",
    "output_root",
    "probe_estimate",
    "require_clean_tree",
    "sha256",
    "train_final_gnn",
]
