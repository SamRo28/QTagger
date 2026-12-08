"""Backups of the final models in MLflow, checked by SHA-256 (before phase 16).

The final models (phase 15) are not versioned: the GNN ones live in the ``rtx3050`` and the
baseline ones in the ``m3pro`` (``results/modelos_finales/``). Their copy is the MLflow run
of each model, on the ``m1pro``:

* every weight file (``modelo.pt`` of the GNN, ``s<seed>.joblib`` of the baseline) and its
  ``modelo.json`` are artifacts at the root of the run whose id is in
  ``<model>/mlflow/run.json``. The GNN training already uploads them; the baseline ones
  are uploaded here (``subir=True``);
* each copy is downloaded again and its SHA-256 compared with the local file and with the
  one recorded in ``modelo.json`` when the model was saved.

It runs on each machine over its own models (``qcclass copias-modelos-finales``) and never
deletes nor replaces a copy: an artifact that is already there and differs is reported.
"""

import json
import logging
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qcclass.circuitos import write_text_durable
from qcclass.seguimiento.registro import RUN_FILE
from qcclass.seguimiento.reintentos import Backoff, retry

logger = logging.getLogger(__name__)

MODEL_INFO = "modelo.json"  # = modelos_finales.MODEL_INFO (that module imports torch)
SPOOL_DIR = "mlflow"
REPORT_FILE = "copias_{machine}.json"


class MissingRunError(ValueError):
    """A model whose MLflow run does not exist yet (its queue was never sent)."""


@dataclass(frozen=True)
class ModelFile:
    """A file of a final model; ``expected`` is the SHA-256 written in ``modelo.json`` when
    the model was saved (``None`` for ``modelo.json`` itself)."""

    name: str
    expected: str | None


@dataclass(frozen=True)
class FinalModel:
    """A folder with a ``modelo.json``, its MLflow run and the files to back up."""

    directory: Path
    run_id: str
    files: tuple[ModelFile, ...]


def sha256(path: Path) -> str:
    """SHA-256 of a file (the same as ``modelos_finales.sha256``, without importing torch)."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weights(info: dict[str, Any], path: Path) -> list[ModelFile]:
    if "pesos" in info:  # GNN
        return [ModelFile(info["pesos"]["archivo"], info["pesos"]["sha256"])]
    if "archivos" in info:  # baseline: one file per kept seed
        return [ModelFile(f["archivo"], f["sha256"]) for f in info["archivos"].values()]
    raise ValueError(f"{path}: no weight files listed (neither 'pesos' nor 'archivos')")


def final_models(root: Path) -> Iterator[FinalModel]:
    """Every final model under ``root`` (folders with a ``modelo.json``), sorted.

    Raises:
        MissingRunError: a model without ``mlflow/run.json`` (its run was never created:
            ``qcclass enviar-pendientes`` first).
    """
    for path in sorted(Path(root).rglob(MODEL_INFO)):
        if SPOOL_DIR in path.relative_to(root).parts:
            continue
        info = json.loads(path.read_text(encoding="utf-8"))
        run_file = path.parent / SPOOL_DIR / RUN_FILE
        if not run_file.is_file():
            raise MissingRunError(
                f"{path.parent}: no MLflow run yet; send its queue first "
                "(qcclass enviar-pendientes)"
            )
        run_id = json.loads(run_file.read_text(encoding="utf-8"))["run_id"]
        files = (*_weights(info, path), ModelFile(MODEL_INFO, None))
        yield FinalModel(path.parent, run_id, files)


def check_backups(
    models: list[FinalModel],
    *,
    root: Path,
    upload: bool,
    client: Any = None,
    backoff: Backoff | None = None,
) -> list[dict[str, Any]]:
    """One row per file: local SHA-256, the one of the MLflow copy, whether it was uploaded
    now and ``ok`` (local = recorded in ``modelo.json`` = copy). A missing copy is uploaded
    only with ``upload``; an existing one is never replaced."""
    if client is None:
        from mlflow import MlflowClient

        from qcclass.seguimiento.mlflow_cliente import configure_client_environment, tracking_uri

        configure_client_environment()
        client = MlflowClient(tracking_uri=tracking_uri())
    backoff = backoff or Backoff.from_env()
    rows = []
    for model in models:
        present = {
            info.path
            for info in retry(
                lambda m=model: client.list_artifacts(m.run_id), what="MLflow", backoff=backoff
            )
        }
        for file in model.files:
            path = model.directory / file.name
            local = sha256(path)
            uploaded = False
            if file.name not in present and upload:
                retry(
                    lambda p=path, m=model: client.log_artifact(m.run_id, str(p)),
                    what="MLflow",
                    backoff=backoff,
                )
                uploaded = True
            copy = None
            if file.name in present or uploaded:
                with tempfile.TemporaryDirectory() as tmp:
                    downloaded = retry(
                        lambda m=model, f=file, t=tmp: client.download_artifacts(
                            m.run_id, f.name, t
                        ),
                        what="MLflow",
                        backoff=backoff,
                    )
                    copy = sha256(Path(downloaded))
            rows.append(
                {
                    "modelo": str(model.directory.relative_to(root)),
                    "archivo": file.name,
                    "run_id": model.run_id,
                    "sha256": local,
                    "sha256_registrado": file.expected,
                    "sha256_copia": copy,
                    "subido": uploaded,
                    "ok": copy == local and file.expected in (None, local),
                }
            )
            if not rows[-1]["ok"]:
                logger.error(
                    "%s/%s: copy %s, local %s, recorded %s",
                    model.directory,
                    file.name,
                    copy,
                    local,
                    file.expected,
                )
    return rows


def write_report(rows: list[dict[str, Any]], root: Path, machine: str) -> Path:
    """``<root>/copias_<machine>.json`` with every row (durable write)."""
    path = Path(root) / REPORT_FILE.format(machine=machine)
    write_text_durable(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", path)
    return path
