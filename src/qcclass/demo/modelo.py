"""The trained GNN seen from the export: load it, run it with traces, explain and embed.

* :func:`load_trained` loads a finished run directory (``resultado.json``, ``arquitectura.json``
  and the last checkpoint) of :func:`qcclass.entrenamiento.gnn.train_block`, read-only.
* :func:`graph_input` builds the model input of a circuit from its gates exactly as the
  dataset does (F4 of :mod:`qcclass.formatos.grafo_dag` and the edge transform of the run).
* :func:`run_traced` gives the traces of one graph as NumPy arrays.
* :func:`integrated_gradients` and :func:`occlusion_drops`: the attributions of phase 16
  (:mod:`qcclass.puesta_a_punto.atribucion`), called unchanged on the CPU model: integrated
  gradients with a zero baseline, a midpoint Riemann sum and a retry with more points when
  completeness fails; block occlusion by F7 label.
* :func:`summaries`: graph summary vectors (input of the heads) and probabilities of many
  graphs, for the unknown detector and the reference map.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from qcclass.entrenamiento.gnn import ARCHITECTURE_FILE, CHECKPOINT_DIR, RESULT_FILE
from qcclass.entrenamiento.puntos_guardado import CheckpointManager
from qcclass.formatos.comun import GateRecord
from qcclass.formatos.grafo_dag import dag_graph
from qcclass.modelos.aristas import EdgeTransform
from qcclass.modelos.gnn import CircuitGNN, GNNConfig


@dataclass
class TrainedModel:
    """A trained model with what describes its run."""

    model: CircuitGNN
    result: dict[str, Any]
    architecture: dict[str, Any]
    directory: Path
    transform: EdgeTransform

    @property
    def config(self) -> GNNConfig:
        """Model configuration."""
        return self.model.config


def load_trained(directory: Path) -> TrainedModel:
    """Load a finished training run (CPU, evaluation mode).

    Raises:
        FileNotFoundError: if the run did not finish (no ``resultado.json``) or has no
            checkpoint.
    """
    directory = Path(directory)
    result_path = directory / RESULT_FILE
    if not result_path.is_file():
        raise FileNotFoundError(f"{result_path} does not exist: the run did not finish")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    architecture = json.loads((directory / ARCHITECTURE_FILE).read_text(encoding="utf-8"))
    loaded = CheckpointManager(directory / CHECKPOINT_DIR).load_latest(map_location="cpu")
    if loaded is None:
        raise FileNotFoundError(f"no checkpoint in {directory / CHECKPOINT_DIR}")
    epoch, states = loaded
    if epoch != result["identidad"]["entrenamiento"]["epocas"]:
        raise ValueError(f"last checkpoint is epoch {epoch}, not the final one")
    model = CircuitGNN(GNNConfig(**architecture["configuracion"]))
    model.load_state_dict(states["modelo"])
    model.eval()
    transform = EdgeTransform(result["identidad"]["entrenamiento"]["variante_aristas"])
    return TrainedModel(model, result, architecture, directory, transform)


def graph_input(gates: list[GateRecord], num_qubits: int, transform: EdgeTransform) -> Data:
    """Model input of a circuit (F4 plus the edge transform)."""
    return transform(dag_graph(gates, num_qubits))


def _numpy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    if isinstance(value, list):
        return [_numpy(v) for v in value]
    if isinstance(value, dict):
        return {k: _numpy(v) for k, v in value.items()}
    return value


@torch.no_grad()
def run_traced(trained: TrainedModel, graph: Data) -> dict[str, Any]:
    """Traces of one graph (``CircuitGNN.forward(trazas=True)``) as NumPy arrays."""
    output = trained.model(Batch.from_data_list([graph]), trazas=True)
    return _numpy(output.trazas)


IG_NODE_BUDGET = 100_000  # nodes per batch of interpolated copies (batching only)


def _as_final(trained: TrainedModel) -> Any:
    """The attributes of ``FinalGNN`` that the phase 16 attributions read (CPU)."""
    from types import SimpleNamespace

    return SimpleNamespace(
        model=trained.model.eval(),
        transform=trained.transform,
        device="cpu",
        node_budget=IG_NODE_BUDGET,
    )


def integrated_gradients(
    trained: TrainedModel, graph: Data, target: int, settings: Any
) -> tuple[np.ndarray, float, int]:
    """Integrated gradients of phase 16 (:func:`qcclass.puesta_a_punto.atribucion.explain_ig`,
    the validated function, unchanged): ``settings.steps`` points and, if the completeness
    criterion fails, ``settings.retry_steps``. Returns the per-node importance, the relative
    completeness error ``|Σ attributions - Δf| / |Δf|`` and the number of points used."""
    from qcclass.puesta_a_punto.atribucion import explain_ig

    result, _ = explain_ig(_as_final(trained), graph, target, settings)
    relative = result.error / abs(result.delta) if result.delta != 0 else float("inf")
    return result.importance, relative, result.steps


@torch.no_grad()
def summaries(
    trained: TrainedModel, graphs: list[Data], *, batch_nodes: int = 100_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summary vectors and probabilities (algorithm, family) of ``graphs``, in order."""
    model = trained.model
    vectors, algorithm, family = [], [], []
    batch: list[Data] = []
    nodes = 0

    def flush() -> None:
        output = model(Batch.from_data_list(batch), trazas=True)
        vectors.append(output.trazas["resumen"].float())
        algorithm.append(output.trazas["prob_algoritmo"])
        family.append(output.trazas["prob_familia"])

    for graph in graphs:
        if batch and nodes + graph.num_nodes > batch_nodes:
            flush()
            batch, nodes = [], 0
        batch.append(graph)
        nodes += graph.num_nodes
    if batch:
        flush()
    return (
        torch.cat(vectors).numpy(),
        torch.cat(algorithm).numpy(),
        torch.cat(family).numpy(),
    )


def stage_descriptions(config: Any, stages: list[str]) -> dict[str, str]:
    """Where every stage of the traces is taken in ``CircuitGNN.forward`` (P4 of the demo),
    for a model with ``config`` (``GNNConfig``)."""
    conv = {"gine": "GINEConv", "gatv2": "GATv2Conv"}[config.tipo_capa]
    virtual = " plus the virtual-node vector of its graph" if config.nodo_virtual else ""
    text = {
        "atributos_entrada": "node attributes as the model reads them (input of the network)",
        "entrada": "Linear(node attributes -> dim), before any message passing; no activation",
        "jumping_knowledge": (
            "Linear(concatenation of capa_1 ... capa_K -> dim) per node, before pooling"
        ),
    }
    for k in range(1, config.capas + 1):
        text[f"capa_{k}"] = (
            f"output of block {k} after the residual: h_{k} = h_in + "
            f"Dropout(ReLU(BatchNorm({conv}(h_in, edges)))), where h_in is "
            f"{'entrada' if k == 1 else f'capa_{k - 1}'}{virtual}; in evaluation dropout is "
            "off and BatchNorm uses its running statistics"
        )
    if missing := [st for st in stages if st not in text]:
        raise ValueError(f"no description for stages {missing}")
    return {st: text[st] for st in stages}


def occlusion_drops(
    trained: TrainedModel, gates: list[GateRecord], num_qubits: int, labels: list[str], target: int
) -> dict[str, float]:
    """Block occlusion of phase 16 (:func:`qcclass.puesta_a_punto.atribucion.occlusion`, the
    validated function, unchanged) on the CPU model of the export: per F7 label, the drop of
    the logit of ``target`` when every gate with that label is removed."""
    from qcclass.puesta_a_punto.atribucion import occlusion

    return occlusion(_as_final(trained), gates, num_qubits, labels, target)
