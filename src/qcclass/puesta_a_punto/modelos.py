"""The final GNN models of ``abierto`` (phase 15), loaded read-only.

Each one is ``results/modelos_finales/gnn/<protocol>/s<seed>/`` with ``modelo.pt`` (the
weights) and ``modelo.json`` (configuration, sizes, classes and the SHA-256 of the weights).
The weights are checked against that SHA-256 before use; the class order is checked against
the label vocabulary, so a target index means the same class in the data and in the model.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from qcclass.entrenamiento.copias import sha256
from qcclass.modelos.aristas import EdgeTransform
from qcclass.modelos.gnn import CircuitGNN, GNNConfig

MODEL_FILE = "modelo.pt"
MODEL_INFO = "modelo.json"


class ModelMismatchError(ValueError):
    """A saved model does not match its ``modelo.json`` or the data."""


@dataclass
class FinalGNN:
    """A final model ready for inference (evaluation mode, on ``device``)."""

    seed: int
    model: CircuitGNN
    transform: EdgeTransform
    info: dict[str, Any]
    device: str

    @property
    def node_budget(self) -> int:
        """Nodes per batch of its training (also the budget of the IG batches)."""
        return int(self.info["configuracion_entrenamiento"]["presupuesto_nodos"])


def load_final_gnn(
    directory: Path, classes: tuple[str, ...], device: str, training: str = "train"
) -> FinalGNN:
    """Load and check one final model (``training``: ``train`` for ``abierto``,
    ``train+val`` for the other protocols).

    Raises:
        ModelMismatchError: if the weights differ from the recorded SHA-256, the classes
            differ from ``classes`` or the model was not trained on ``training``.
    """
    directory = Path(directory)
    info = json.loads((directory / MODEL_INFO).read_text(encoding="utf-8"))
    weights = directory / info["pesos"]["archivo"]
    if sha256(weights) != info["pesos"]["sha256"]:
        raise ModelMismatchError(f"{weights}: SHA-256 differs from {MODEL_INFO}")
    if tuple(info["clases"]) != tuple(classes):
        raise ModelMismatchError(f"{directory}: classes differ from the label vocabulary")
    if info["entrenamiento_con"] != training:
        raise ModelMismatchError(f"{directory}: trained on {info['entrenamiento_con']}")
    config = GNNConfig.from_mapping(info["configuracion_modelo"], **info["dimensiones"])
    model = CircuitGNN(config)
    state = torch.load(weights, map_location="cpu", weights_only=True)["modelo"]
    model.load_state_dict(state)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    transform = EdgeTransform(info["configuracion_entrenamiento"]["variante_aristas"])
    return FinalGNN(int(info["semilla"]), model, transform, info, device)
