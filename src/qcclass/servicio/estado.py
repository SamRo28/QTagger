"""The unknown detector and the size limits of the live service, built once.

The detector is the one of the final export (:func:`qcclass.demo.definitiva.reference_detector`:
class means and covariance of the train vectors of the reference network of ``abierto``,
threshold of phase 16), which needs the whole train set and takes about 30 s. The limits are
the largest circuit the final networks saw in training. Both are kept in one small ``.npz`` file
with the key that produced them (dataset fingerprint, weights, acceptance, tolerance and
phase 16 summary): a server needs no dataset if the file is there and matches. Reading the
splits goes through :func:`qcclass.puesta_a_punto.datos.load_sets`, which only returns train
and val and fails on anything else.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qcclass.demo.desconocidos import Mahalanobis

logger = logging.getLogger(__name__)

EXPERIMENT = "servicio"


@dataclass(frozen=True)
class ServiceState:
    """The detector and the largest training circuit."""

    detector: Mahalanobis
    max_qubits: int
    max_gates: int
    key: dict[str, Any]


def save_state(path: Path, state: ServiceState) -> None:
    """Write ``state`` (a temporary file renamed into place)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            classes=np.array(state.detector.classes),
            means=state.detector.means,
            precision=state.detector.precision,
            threshold=np.float64(state.detector.threshold),
            acceptance=np.float64(state.detector.acceptance),
            max_qubits=np.int64(state.max_qubits),
            max_gates=np.int64(state.max_gates),
            key=np.array(json.dumps(state.key, sort_keys=True)),
        )
    temporary.replace(path)


def load_state(path: Path, key: dict[str, Any]) -> ServiceState | None:
    """The state in ``path`` if it was built with ``key``; ``None`` if missing or different."""
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        stored = json.loads(str(data["key"]))
        if stored != json.loads(json.dumps(key, sort_keys=True)):
            return None
        detector = Mahalanobis(
            classes=tuple(str(c) for c in data["classes"]),
            means=data["means"],
            precision=data["precision"],
            threshold=float(data["threshold"]),
            acceptance=float(data["acceptance"]),
        )
        return ServiceState(detector, int(data["max_qubits"]), int(data["max_gates"]), stored)


def training_limits(
    config: Any, splits: Any, protocols: dict[str, tuple[str, ...]]
) -> tuple[int, int]:
    """The largest qubits and gates the final networks saw in training: the smaller of the
    maxima of the protocols (``protocols``: name -> the sets its final model trained on).

    Raises:
        ForbiddenSetError: if a set other than train and val is asked for.
    """
    from qcclass.puesta_a_punto.datos import load_sets

    qubits, gates = [], []
    for protocol, sets in protocols.items():
        tables = load_sets(config, splits, protocol, EXPERIMENT)
        rows = [tables.train]
        if "val" in sets:
            rows += [tables.known_val, tables.variants_val]
        rows = [r for r in rows if len(r)]
        qubits.append(max(int(r["n_qubits"].astype(int).max()) for r in rows))
        gates.append(max(int(r["n_puertas"].astype(int).max()) for r in rows))
    return min(qubits), min(gates)
