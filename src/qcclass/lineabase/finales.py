"""Final models of the baseline (phase 15, ``qcclass modelos-finales-linea-base``): the
finalist of every rung refitted on train + val of every protocol; never the test set.

* **Finalists.** The studies named in ``linea_base.estudios`` of the final-models
  configuration (those of the pre-registration); their parameters are read from
  ``<resultados>/baseline/estudios/<study>/resultado.json``, which must be an algorithm
  study of that rung.
* **Data.** The same training rows, cap and loss weights as the GNN final models
  (:func:`~qcclass.entrenamiento.bloques.load_final_fold`); the algorithm target only (the
  finalists were chosen with it). Features as in the phase 10: E7 and F3 from the F3 file, WL
  from the F4 graphs (cached in ``<resultados>/baseline/cache``), with the column choice made
  on the training rows only.
* **Seeds.** One model per seed of ``linea_base.semillas``. A rung of
  ``comprobar_determinismo`` (WL: histogram gradient boosting without early stopping) is
  fitted with every seed and its training probabilities must be bit-for-bit identical; then
  only the model of the first seed is kept and the rung has no seed dimension. If they differ
  the command stops (:class:`NotDeterministicError`): the pre-registration says to stop and
  ask.
* **Files.** ``<resultados>/modelos_finales/linea_base/<protocol>/<rung>/``: ``s<seed>.joblib``
  (model, kept columns, parameters, classes) and ``modelo.json`` (study, parameters, seeds,
  SHA-256 of every model file, training F1 per seed, git commit, dataset version), written
  last; with it the rung is done and a relaunch skips it.
* **MLflow.** One run per protocol and rung, with ``modelo.json`` and the training F1 of every
  seed; the model files stay on disk (their SHA-256 is in ``modelo.json``). The run never
  waits for the server (queue on disk, ``qcclass enviar-pendientes``).
* **Probe** (``--prueba``): ``prueba.protocolos_linea_base`` with ``prueba.semillas_linea_base``,
  in ``modelos_finales_prueba/``, and the time estimate (``prueba_tiempos_linea_base.csv``).
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from qcclass.circuitos import write_text_durable
from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.entrenamiento.bloques import head_index, load_final_fold, sample_weights
from qcclass.entrenamiento.modelos_finales import (
    BASELINE_DIR,
    MODEL_INFO,
    FinalModelsConfig,
    output_root,
    require_clean_tree,
    sha256,
)
from qcclass.evaluacion.metricas import confusion, scores_from_confusion
from qcclass.lineabase.clasificadores import build, fit, full_probabilities, prepare
from qcclass.lineabase.configuracion import BaselineConfig
from qcclass.lineabase.ejecutar import CACHE_DIR, output_dir
from qcclass.lineabase.estudio import RESULT_FILE, STUDIES_DIR, FeatureStore
from qcclass.lineabase.resumen import TARGET_FOR_FINALISTS
from qcclass.seguimiento.mlflow_cliente import flatten
from qcclass.seguimiento.procedencia import start_provenance
from qcclass.seguimiento.registro import ResilientRun, send_pending

logger = logging.getLogger(__name__)

TIMES_FILE = "prueba_tiempos_linea_base.csv"


class NotDeterministicError(RuntimeError):
    """A rung that should be deterministic gave different models for different seeds."""


@dataclass(frozen=True)
class Finalist:
    """A finalist study of the baseline."""

    rung: str
    study: str
    classifier: str
    params: dict[str, Any]


def load_finalists(config: DatasetConfig, final: FinalModelsConfig) -> list[Finalist]:
    """The finalist studies of the configuration, with their parameters.

    Raises:
        ValueError: if a study is missing or is not an algorithm study of its rung.
    """
    finalists = []
    for rung, study in final.baseline_studies.items():
        path = output_dir(config) / STUDIES_DIR / study / RESULT_FILE
        if not path.is_file():
            raise ValueError(f"finalist study {study} not found ({path})")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["peldano"] != rung or result["objetivo"] != TARGET_FOR_FINALISTS:
            raise ValueError(
                f"{study} is a {result['objetivo']} study of {result['peldano']}, not an "
                f"{TARGET_FOR_FINALISTS} study of {rung}"
            )
        finalists.append(Finalist(rung, study, result["clasificador"], result["parametros"]))
    return finalists


def _macro_f1(y: np.ndarray, probabilities: np.ndarray) -> float:
    matrix = confusion(y, probabilities.argmax(axis=1), probabilities.shape[1])
    return float(scores_from_confusion(matrix)["f1_macro"])


def _dump_durable(content: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        joblib.dump(content, handle, compress=3)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def fit_rung(
    finalist: Finalist,
    features: Any,
    y: np.ndarray,
    train: np.ndarray,
    weights: np.ndarray | None,
    *,
    seeds: tuple[int, ...],
    deterministic: bool,
    n_classes: int,
) -> tuple[list[tuple[int, Any]], dict[int, float], np.ndarray | None]:
    """Fit ``finalist`` with every seed; returns the models to keep, the training F1 of
    every seed and the kept columns.

    Raises:
        NotDeterministicError: if ``deterministic`` and two seeds give different training
            probabilities.
    """
    prepared = prepare(features, train, train, finalist.classifier, finalist.params)
    sparse = sp.issparse(prepared.train)
    kept, scores, reference = [], {}, None
    for seed in seeds:
        model = build(finalist.classifier, finalist.params, seed, sparse=sparse)
        fit(model, prepared.train, y[train], weights)
        probabilities = full_probabilities(model, prepared.train, n_classes)
        scores[seed] = _macro_f1(y[train], probabilities)
        if deterministic:
            if reference is None:
                reference = probabilities
                kept.append((seed, model))
            elif not np.array_equal(reference, probabilities):
                difference = float(np.abs(reference - probabilities).max())
                raise NotDeterministicError(
                    f"{finalist.rung}: seed {seed} differs from seed {seeds[0]} (largest "
                    f"probability difference {difference:.3g}); the pre-registration says to "
                    "stop and ask"
                )
        else:
            kept.append((seed, model))
    return kept, scores, prepared.columns


def train_final_baseline(
    config: DatasetConfig,
    splits: SplitsConfig,
    final: FinalModelsConfig,
    baseline: BaselineConfig,
    *,
    probe: bool = False,
) -> list[dict[str, Any]]:
    """Fit every baseline final model (or the probe); returns one summary row per rung and
    protocol."""
    if not probe:
        require_clean_tree(config.rutas.raiz)
    finalists = load_finalists(config, final)
    root = output_root(config, probe)
    protocols = final.probe.baseline_protocols if probe else final.baseline_protocols
    seeds = final.probe.baseline_seeds if probe else final.baseline_seeds
    mlflow_experiment = final.probe.mlflow_experiment if probe else final.mlflow_experiment
    provenance = start_provenance(config, final.name, device="cpu")
    send_pending(root, block=False)
    rows = []
    for protocol in protocols:
        pool, fold = load_final_fold(config, splits, protocol, final.name)
        store = FeatureStore(config, pool, baseline, output_dir(config) / CACHE_DIR)
        y = pool.rows[f"y_{TARGET_FOR_FINALISTS}"].to_numpy()
        train = head_index(pool, fold.train_index, TARGET_FOR_FINALISTS)
        weights = sample_weights(pool, train, TARGET_FOR_FINALISTS, fold)
        classes = pool.class_names(TARGET_FOR_FINALISTS)
        for finalist in finalists:
            directory = root / BASELINE_DIR / protocol / finalist.rung
            info_path = directory / MODEL_INFO
            if info_path.is_file():
                stored = json.loads(info_path.read_text(encoding="utf-8"))
                if stored.get("estudio") != finalist.study:
                    raise ValueError(f"{directory} holds a model of {stored.get('estudio')}")
                logger.info("%s %s: already fitted (%s)", protocol, finalist.rung, directory)
                rows.append({**_row(stored), "reutilizado": True})
                continue
            deterministic = finalist.rung in final.deterministic
            start = time.perf_counter()
            models, scores, columns = fit_rung(
                finalist,
                store.matrix(finalist.rung, finalist.params),
                y,
                train,
                weights,
                seeds=seeds,
                deterministic=deterministic,
                n_classes=len(classes),
            )
            seconds = time.perf_counter() - start
            files = {}
            for seed, model in models:
                path = directory / f"s{seed}.joblib"
                _dump_durable(
                    {
                        "modelo": model,
                        "columnas": columns,
                        "parametros": finalist.params,
                        "peldano": finalist.rung,
                        "clasificador": finalist.classifier,
                        "semilla": seed,
                        "clases": list(classes),
                    },
                    path,
                )
                files[str(seed)] = {"archivo": path.name, "sha256": sha256(path)}
            tags = provenance.tags
            info = {
                "modelo": finalist.rung,
                "estudio": finalist.study,
                "clasificador": finalist.classifier,
                "parametros": finalist.params,
                "columnas_f3": store.names(finalist.rung),
                "protocolo": protocol,
                "entrenamiento_con": "train+val",
                "semillas": list(seeds),
                "determinista": deterministic,
                "semillas_comprobadas": list(seeds) if deterministic else [],
                "archivos": files,
                "f1_macro_entrenamiento": {str(s): v for s, v in scores.items()},
                "circuitos_entrenamiento": int(len(train)),
                "segundos": seconds,
                "clases": list(classes),
                "git_commit": tags.get("git_commit", ""),
                "git_sucio": tags.get("git_sucio", ""),
                "version_dataset": tags.get("version_dataset", ""),
                "huella_dataset": tags.get("huella_dataset", ""),
                "equipo": provenance.machine,
                "procedencia": tags,
            }
            write_text_durable(json.dumps(info, indent=2, ensure_ascii=False) + "\n", info_path)
            _log_run(info, info_path, provenance.tags, mlflow_experiment, final.name)
            logger.info(
                "%s %s: %d models, training F1 %.4f (%.0f s)",
                protocol,
                finalist.rung,
                len(models),
                float(np.mean(list(scores.values()))),
                seconds,
            )
            rows.append({**_row(info), "reutilizado": False})
    if probe:
        estimate = probe_estimate(rows, len(final.baseline_seeds), len(final.baseline_protocols))
        if len(estimate):  # a relaunch that reuses every probe run keeps the estimate
            root.mkdir(parents=True, exist_ok=True)
            estimate.to_csv(root / TIMES_FILE, index=False)
    return rows


def _log_run(
    info: dict[str, Any], path: Path, tags: dict[str, str], experiment: str, name: str
) -> None:
    run = ResilientRun(
        experiment=experiment,
        run_name=f"{name}.{info['modelo']}.{info['protocolo']}",
        tags={**tags, "modelo": info["modelo"], "protocolo": info["protocolo"]},
        spool=path.parent / "mlflow",
    )
    if run.fresh:
        run.log_params(
            flatten(
                {
                    "estudio": info["estudio"],
                    "clasificador": info["clasificador"],
                    "parametros": info["parametros"],
                    "protocolo": info["protocolo"],
                    "semillas": info["semillas"],
                    "determinista": info["determinista"],
                }
            )
        )
        for seed, value in info["f1_macro_entrenamiento"].items():
            run.log_metrics({"f1_macro_entrenamiento": value}, step=int(seed))
        run.log_metrics({"segundos": info["segundos"]})
        run.log_artifact(path)
    run.close("FINISHED")


def _row(info: dict[str, Any]) -> dict[str, Any]:
    scores = list(info["f1_macro_entrenamiento"].values())
    return {
        "protocolo": info["protocolo"],
        "modelo": info["modelo"],
        "modelos_guardados": len(info["archivos"]),
        "f1_macro_entrenamiento": float(np.mean(scores)),
        "segundos": info["segundos"],
        "semillas_probadas": len(info["semillas"]),
    }


def probe_estimate(rows: list[dict[str, Any]], seeds: int, protocols: int) -> pd.DataFrame:
    """Minutes of every rung for the full run: probe seconds per seed x ``seeds`` x
    ``protocols`` (every protocol has about the size of the probe's)."""
    table = []
    for row in rows:
        if row["reutilizado"]:
            continue
        per_seed = row["segundos"] / row["semillas_probadas"]
        table.append(
            {
                "modelo": row["modelo"],
                "protocolo_prueba": row["protocolo"],
                "segundos_por_semilla": round(per_seed, 1),
                "minutos": round(per_seed * seeds * protocols / 60, 1),
            }
        )
    return pd.DataFrame(table)
