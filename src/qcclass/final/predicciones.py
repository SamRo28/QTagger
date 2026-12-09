"""Predictions of the final models (phase 15) on the evaluated rows, one per seed.

* **GNN** (``<modelos>/gnn/<protocol>/s<seed>/``): weights checked against the SHA-256 of
  ``modelo.json``, the class order against the label vocabulary, and the training set
  (``train`` for ``abierto``, ``train+val`` otherwise). Algorithm and family probabilities
  (softmax of the logits) and, for the unknowns, the logits and summary vectors.
* **Baseline** (``<modelos>/linea_base/<protocol>/<rung>/``): every ``s<seed>.joblib``
  checked against the SHA-256 of ``modelo.json``; a deterministic rung (WL) has one file and
  no seed dimension. Features as in the phase 15: E7 and F3 from the F3 file
  (``columnas_f3``), WL hashed from the F4 graphs (no vocabulary, so nothing is learnt from
  the evaluated rows) with the columns kept at training. Algorithm head only (the finalists
  were trained with it).

Every model file used is listed with its SHA-256 (:attr:`ModelPredictions.files`).
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import scipy.sparse as sp
from scipy.special import softmax

from qcclass.config import DatasetConfig
from qcclass.entrenamiento.copias import sha256
from qcclass.puesta_a_punto.modelos import MODEL_INFO, ModelMismatchError

logger = logging.getLogger(__name__)

GNN = "gnn"
TRAIN_ONLY = "train"
TRAIN_AND_VAL = "train+val"


@dataclass
class ModelPredictions:
    """Predictions of one model (all its seeds) on the rows ``ids`` of one protocol."""

    model: str
    protocol: str
    seeds: tuple[int, ...]
    ids: list[str]
    algorithm: np.ndarray  # (S, n, K) probabilities
    family: np.ndarray | None = None  # (S, n, F) probabilities (GNN)
    files: dict[str, str] = field(default_factory=dict)  # relative path -> SHA-256

    @property
    def deterministic(self) -> bool:
        return len(self.seeds) == 1 and self.model != GNN

    def predicted(self) -> np.ndarray:
        """``(S, n)`` predicted algorithm classes."""
        return self.algorithm.argmax(axis=-1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"ids": np.asarray(self.ids), "semillas": np.asarray(self.seeds)}
        arrays["algoritmo"] = self.algorithm.astype(np.float32)
        if self.family is not None:
            arrays["familia"] = self.family.astype(np.float32)
        np.savez_compressed(path, **arrays)


# ---- GNN ------------------------------------------------------------------------------


def gnn_outputs(gnn: Any, graphs: list) -> dict[str, np.ndarray]:
    """Logits of both heads and summary vectors of the (raw) graphs, in order."""
    from qcclass.puesta_a_punto import atribucion

    algorithm, family, vectors = atribucion.infer_heads(gnn, [gnn.transform(g) for g in graphs])
    return {"algoritmo": algorithm, "familia": family, "vectores": vectors}


def load_gnn(directory: Path, classes: tuple[str, ...], families: tuple[str, ...], **kw: Any):
    """:func:`qcclass.puesta_a_punto.modelos.load_final_gnn` plus the family order."""
    from qcclass.puesta_a_punto.modelos import load_final_gnn

    gnn = load_final_gnn(directory, classes, **kw)
    if tuple(gnn.info.get("familias", families)) != tuple(families):
        raise ModelMismatchError(f"{directory}: families differ from the label vocabulary")
    return gnn


# ---- baseline ---------------------------------------------------------------------------


def baseline_info(directory: Path, classes: tuple[str, ...]) -> dict[str, Any]:
    """``modelo.json`` of a baseline final model, checked.

    Raises:
        ModelMismatchError: other classes or another training set.
    """
    info = json.loads((directory / MODEL_INFO).read_text(encoding="utf-8"))
    if tuple(info["clases"]) != tuple(classes):
        raise ModelMismatchError(f"{directory}: classes differ from the label vocabulary")
    if info["entrenamiento_con"] != TRAIN_AND_VAL:
        raise ModelMismatchError(f"{directory}: trained on {info['entrenamiento_con']}")
    return info


def baseline_features(
    config: DatasetConfig,
    info: dict[str, Any],
    ids: list[str],
    wl_settings: Any,
    cache: Path,
    columns: np.ndarray | None,
) -> Any:
    """Inputs of a baseline model for ``ids`` (see the module docstring)."""
    from qcclass.lineabase.caracteristicas import f3_table, wl_features

    if info["columnas_f3"] is not None:
        return f3_table(config, ids, info["columnas_f3"]).to_numpy(dtype=float)
    matrix = wl_features(config, ids, wl_settings, cache).matrix(int(info["parametros"]["h"]))
    if columns is not None:
        matrix = matrix[:, columns]
    if info["clasificador"] == "hist_gradient_boosting":
        return matrix.toarray()
    return matrix.tocsr() if sp.issparse(matrix) else matrix


def baseline_predictions(
    config: DatasetConfig,
    directory: Path,
    protocol: str,
    ids: list[str],
    classes: tuple[str, ...],
    *,
    expected_seeds: tuple[int, ...],
    wl_settings: Any,
    cache: Path,
    root: Path,
) -> ModelPredictions:
    """Probabilities of every seed of a baseline final model on ``ids``.

    Raises:
        ModelMismatchError: a file differs from its SHA-256 or the seeds differ from the
            configuration (a deterministic rung keeps only the first seed).
    """
    from qcclass.lineabase.clasificadores import full_probabilities

    info = baseline_info(directory, classes)
    seeds = tuple(int(s) for s in info["archivos"])
    wanted = expected_seeds[:1] if info["determinista"] else expected_seeds
    if seeds != tuple(wanted):
        raise ModelMismatchError(f"{directory}: seeds {seeds}, expected {tuple(wanted)}")
    probabilities, files, features = [], {}, {}
    for seed in seeds:
        entry = info["archivos"][str(seed)]
        path = directory / entry["archivo"]
        digest = sha256(path)
        if digest != entry["sha256"]:
            raise ModelMismatchError(f"{path}: SHA-256 differs from {MODEL_INFO}")
        files[path.relative_to(root).as_posix()] = digest
        stored = joblib.load(path)
        columns = stored["columnas"]
        key = None if columns is None else tuple(np.asarray(columns).tolist())
        if key not in features:
            features[key] = baseline_features(config, info, ids, wl_settings, cache, columns)
        probabilities.append(full_probabilities(stored["modelo"], features[key], len(classes)))
    return ModelPredictions(
        model=info["modelo"],
        protocol=protocol,
        seeds=seeds,
        ids=list(ids),
        algorithm=np.stack(probabilities),
        files=files,
    )


def probabilities(logits: np.ndarray) -> np.ndarray:
    return softmax(np.asarray(logits, dtype=float), axis=-1)
