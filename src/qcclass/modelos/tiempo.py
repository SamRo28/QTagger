"""Time model of the GNN on one machine: predicted hours of a search trial.

Fitted on the ``estimaciones`` of ``<resultados>/medicion/calibracion_gnn_<machine>.json``
(``qcclass calibrar-gnn``) plus, when it exists, those of
``tiempos_busqueda_gnn_<machine>.json`` (median times of the complete trials of a search,
``qcclass informe-busqueda-gnn``): ``log(s per training epoch) = a + b log(dim) +
c log(capas) + d [gatv2] + e [nodo_virtual] + f [atencion]`` by least squares (the virtual
node and the attention pooling were added after the phase 12 search, where the four-term
model under-predicted the GATv2 of the rtx3050 by up to 1.35); the evaluation of the
held-out block costs the mean ratio ``s per evaluation / s per epoch`` of the same entries.
A trial of ``epocas`` epochs on ``bloques`` blocks with one evaluation every ``evaluar_cada``
epochs takes ``bloques * (epocas + ceil(epocas / evaluar_cada) * ratio) * s_epoch *
sobrecoste`` seconds; ``sobrecoste`` covers what the model leaves out (data loading,
checkpoints) and its error, measured in the search (`modelo_tiempo.csv` of the report).
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPORT_FILE = "calibracion_gnn_{machine}.json"
SEARCH_TIMES_FILE = "tiempos_busqueda_gnn_{machine}.json"
TERMS = ("constante", "log_dim", "log_capas", "gatv2", "nodo_virtual", "atencion")


def _features(model: dict[str, Any]) -> list[float]:
    return [
        1.0,
        math.log(float(model.get("dim", 64))),
        math.log(float(model.get("capas", 3))),
        float(model.get("tipo_capa", "gine") == "gatv2"),
        float(bool(model.get("nodo_virtual", False))),
        float(model.get("agregacion", "media_max") == "atencion"),
    ]


@dataclass(frozen=True)
class TimeModel:
    """Fitted time model (see the module docstring)."""

    coefficients: tuple[float, ...]
    evaluation_ratio: float

    @classmethod
    def fit(cls, estimates: list[dict[str, Any]]) -> "TimeModel":
        """Fit on calibration estimates (entries without an error)."""
        rows = [e for e in estimates if "segundos_entrenamiento_epoca" in e]
        if len(rows) < len(TERMS):
            raise ValueError(f"the time model needs at least {len(TERMS)} measured configurations")
        x = np.array([_features(e["modelo"]) for e in rows])
        y = np.log([e["segundos_entrenamiento_epoca"] for e in rows])
        coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
        ratio = float(
            np.mean([e["segundos_evaluacion"] / e["segundos_entrenamiento_epoca"] for e in rows])
        )
        return cls(tuple(float(c) for c in coefficients), ratio)

    @classmethod
    def load(cls, results: Path, machine: str) -> "TimeModel | None":
        """Model of ``machine`` from its calibration report and its search times, or ``None``
        if there is no calibration."""
        folder = Path(results) / "medicion"
        path = folder / REPORT_FILE.format(machine=machine)
        if not path.is_file():
            return None
        estimates = list(json.loads(path.read_text(encoding="utf-8"))["estimaciones"])
        search = folder / SEARCH_TIMES_FILE.format(machine=machine)
        if search.is_file():
            estimates += json.loads(search.read_text(encoding="utf-8"))["estimaciones"]
        return cls.fit(estimates)

    def epoch_seconds(self, model: dict[str, Any]) -> float:
        """Predicted training seconds per epoch."""
        return float(math.exp(np.dot(self.coefficients, _features(model))))

    def trial_hours(
        self,
        model: dict[str, Any],
        *,
        epochs: int,
        blocks: int,
        evaluate_every: int,
        overhead: float,
    ) -> float:
        """Predicted hours of a trial (see the module docstring)."""
        evaluations = math.ceil(epochs / evaluate_every)
        seconds = blocks * (epochs + evaluations * self.evaluation_ratio)
        return seconds * self.epoch_seconds(model) * overhead / 3600
