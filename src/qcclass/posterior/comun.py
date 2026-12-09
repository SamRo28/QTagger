"""What every post-hoc analysis shares (pre-registration, sec. 7).

* **Rows:** the evaluated rows of a protocol, read with :func:`versionado.posterior_permit`,
  so every read of test appends ``posterior=<name>`` to ``results/accesos_test.log``.
* **Predictions:** the ones the final evaluation saved (``results/final/predicciones/``,
  not versioned, restored from the phase 17 backup); each file is checked against the
  SHA-256 recorded from that backup before it is used. No model is run again.
* **Outputs:** ``results/posterior/<name>/`` with ``RESUMEN.md`` (titled «Análisis
  posterior»), ``resumen.json`` (``"analisis_posterior": true``) and CSV tables, and one run
  in the MLflow experiment ``posterior`` tagged ``posterior=true``. Nothing here writes into
  ``results/final/``.
"""

import json
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from qcclass.circuitos import write_text_durable
from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.final.datos import Mode, evaluated_rows
from qcclass.final.predicciones import ModelPredictions
from qcclass.versionado import file_sha256, posterior_permit

POSTERIOR_DIR = "posterior"
FINAL_DIR = "final"
PREDICTIONS_DIR = "predicciones"
REPORT_FILE = "RESUMEN.md"
SUMMARY_FILE = "resumen.json"
NOTICE = (
    "> **Análisis posterior** (sec. 7 del pre-registro): no estaba en el plan, no tiene "
    "veredictos ni corrección de Holm y no sustituye ninguna cifra de `results/final/`. "
)
WITH_INTERVALS = "Los intervalos del 95 % (bootstrap de grupos y semillas, D3) son descriptivos."
DESCRIPTIVE = "Es descriptivo: sin intervalos, con pocas filas por celda."


class PredictionMismatchError(ValueError):
    """A saved prediction file differs from the one in the phase 17 backup."""


@dataclass(frozen=True)
class PosteriorConfig:
    """``configs/experimentos/posterior.yaml``."""

    mlflow_experiment: str
    final_evaluation: Path
    evaluation: Path
    manifest: Path
    analyses: dict[str, dict[str, Any]]


def load_posterior_config(path: Path, root: Path) -> PosteriorConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PosteriorConfig(
        mlflow_experiment=str(data["experimento_mlflow"]),
        final_evaluation=Path(root) / data["evaluacion_final"],
        evaluation=Path(root) / data["evaluacion"],
        manifest=Path(root) / data["predicciones_sha256"],
        analyses={str(k): dict(v) for k, v in data["analisis"].items()},
    )


def clean_commit(config: DatasetConfig) -> str:
    """The commit an analysis runs from; the versioned files must have no changes.

    Raises:
        DirtyWorkingTreeError: with uncommitted changes.
    """
    from qcclass.entrenamiento.modelos_finales import require_clean_tree

    return require_clean_tree(config.rutas.raiz)["git_commit"]


def output_root(config: DatasetConfig, name: str) -> Path:
    return config.rutas.resultados / POSTERIOR_DIR / name


def posterior_rows(
    config: DatasetConfig,
    splits: SplitsConfig,
    protocol: str,
    name: str,
    *,
    with_unknowns: bool = False,
) -> pd.DataFrame:
    """The evaluated rows of ``protocol`` as the final evaluation built them; the read of
    test is logged as the post-hoc analysis ``name``."""
    mode = Mode(rehearsal=False, permit=posterior_permit(config, name))
    return evaluated_rows(
        config, splits, protocol, mode, f"{POSTERIOR_DIR}.{name}", with_unknowns=with_unknowns
    )


def saved_predictions(
    config: DatasetConfig, manifest: Path, protocol: str, model: str
) -> ModelPredictions:
    """The predictions the final evaluation saved, checked against the backup.

    Raises:
        PredictionMismatchError: if the file is not the one of the backup.
    """
    path = config.rutas.resultados / FINAL_DIR / PREDICTIONS_DIR / protocol / f"{model}.npz"
    recorded = json.loads(Path(manifest).read_text(encoding="utf-8"))["archivos"]
    key = path.relative_to(config.rutas.resultados).as_posix()
    if key not in recorded or file_sha256(path) != recorded[key]:
        raise PredictionMismatchError(f"{path}: not the file of the phase 17 backup")
    with np.load(path, allow_pickle=False) as stored:
        return ModelPredictions(
            model=model,
            protocol=protocol,
            seeds=tuple(int(s) for s in stored["semillas"]),
            ids=[str(i) for i in stored["ids"]],
            algorithm=stored["algoritmo"],
            family=stored["familia"] if "familia" in stored.files else None,
        )


def aligned(predictions: ModelPredictions, ids: pd.Series) -> ModelPredictions:
    """``predictions`` restricted to ``ids``, in their order.

    Raises:
        PredictionMismatchError: if some id has no prediction.
    """
    position = {identifier: i for i, identifier in enumerate(predictions.ids)}
    if missing := [i for i in ids if i not in position]:
        raise PredictionMismatchError(f"{len(missing)} rows without prediction, e.g. {missing[0]}")
    index = np.array([position[i] for i in ids])
    return ModelPredictions(
        model=predictions.model,
        protocol=predictions.protocol,
        seeds=predictions.seeds,
        ids=list(ids),
        algorithm=predictions.algorithm[:, index],
        family=None if predictions.family is None else predictions.family[:, index],
    )


def per_class_f1(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F1 of every class of confusion matrices ``(..., K, K)`` and whether it is present."""
    cm = np.asarray(matrices, dtype=float)
    true, predicted = cm.sum(axis=-1), cm.sum(axis=-2)
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    present = true > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(present, 2 * hits / (true + predicted), 0.0)
    return f1, present


def confusions(y_true: np.ndarray, predicted: np.ndarray, n_classes: int) -> np.ndarray:
    """Per-seed confusion matrices ``(S, K, K)`` of ``(S, n)`` predictions."""
    out = np.zeros((predicted.shape[0], n_classes, n_classes))
    for s, row in enumerate(predicted):
        np.add.at(out[s], (np.asarray(y_true, dtype=int), np.asarray(row, dtype=int)), 1)
    return out


def spread(values: np.ndarray) -> dict[str, float | None]:
    """Mean and sample deviation (``None`` with one value)."""
    values = np.asarray(values, dtype=float)
    deviation = float(values.std(ddof=1)) if len(values) > 1 else None
    return {"media": float(values.mean()), "desviacion": deviation}


def pct(value: float | None, digits: int = 1) -> str:
    missing = value is None or not np.isfinite(value)  # NaN: a pandas cell that held None
    return "—" if missing else f"{100 * value:.{digits}f}"


def pct_spread(entry: dict[str, float | None]) -> str:
    return f"{pct(entry['media'])} ± {pct(entry['desviacion'])}"


def markdown_table(frame: pd.DataFrame) -> list[str]:
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.to_numpy()]
    return [header, rule, *body]


def write_outputs(
    config: DatasetConfig,
    name: str,
    title: str,
    summary: dict[str, Any],
    report: list[str],
    tables: dict[str, pd.DataFrame],
    git_commit: str,
    *,
    intervals: bool = True,
) -> Path:
    """``RESUMEN.md``, ``resumen.json`` and the CSV tables of one analysis (``git_commit``:
    the clean commit it ran from, see :func:`clean_commit`)."""
    from qcclass.versionado import version_stamp

    root = output_root(config, name)
    root.mkdir(parents=True, exist_ok=True)
    summary = {
        "analisis_posterior": True,
        "nombre": name,
        "titulo": title,
        "git_commit": git_commit,
        **version_stamp(config),
        **summary,
    }
    write_text_durable(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", root / SUMMARY_FILE
    )
    for file, table in tables.items():
        table.to_csv(root / file, index=False)
    notice = NOTICE + (WITH_INTERVALS if intervals else DESCRIPTIVE)
    text = [f"# Análisis posterior {name}: {title}", "", notice, "", *report]
    write_text_durable("\n".join(text).rstrip() + "\n", root / REPORT_FILE)
    return root


def log_run(config: DatasetConfig, settings: PosteriorConfig, name: str) -> bool:
    """One MLflow run with the outputs (queued on disk if the server does not answer)."""
    from qcclass.seguimiento.entorno import machine
    from qcclass.seguimiento.registro import ResilientRun

    root = output_root(config, name)
    run = ResilientRun(
        experiment=settings.mlflow_experiment,
        run_name=f"{POSTERIOR_DIR}.{name}",
        tags={
            "posterior": "true",
            "analisis": name,
            "equipo": machine(socket.gethostname()),
        },
        spool=root / "mlflow",
    )
    for path in sorted(root.iterdir()):
        if path.is_file():
            run.log_artifact(path)
    return run.close("FINISHED")
