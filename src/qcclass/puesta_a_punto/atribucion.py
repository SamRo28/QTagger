"""Attributions of the final models: integrated gradients, GNNExplainer and occlusion.

All three explain the logit of the **real** class of the algorithm head (sec. 5.3).

* :func:`integrated_gradients`: the input node attributes are the variable, the baseline is
  every attribute at 0 with the edges fixed, and the integral is a midpoint Riemann sum of
  ``steps`` points. The interpolated copies of one graph are run in batches of at most the
  node budget of the training. The importance of a gate is the signed sum of the
  attributions of its attributes. Completeness (sec. 5.3): with ``Δf = f(x) - f(x')`` and
  ``e = |Σ attributions - Δf|``, accepted if ``e / |Δf| <= error_relativo`` or
  ``e <= error_absoluto``; :func:`explain_ig` repeats a failure with ``pasos_reintento``.
* :func:`gnnexplainer`: ``GNNExplainer(epochs, lr)`` of PyG with one mask value per node
  (``node_mask_type="object"``) and no edge mask; the importance of a gate is its mask.
  The random start of the mask is seeded per circuit and model.
* :func:`occlusion`: every F7 block (all the gates with one F7 label) is removed from the
  circuit, the F4 graph of the remaining gates is rebuilt (dependencies and layers
  recomputed) and the drop of the logit of the real class is the importance of every gate
  of that block. Removing every gate leaves no graph: that block gets NaN.

:func:`infer` gives logits and summary vectors of many graphs (no gradients).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from qcclass.formatos.comun import GateRecord
from qcclass.formatos.grafo_dag import dag_graph
from qcclass.puesta_a_punto.configuracion import ExplainerSettings, IGSettings
from qcclass.puesta_a_punto.modelos import FinalGNN
from qcclass.semillas import derive_seed


def _replicas(graph: Data, x: torch.Tensor) -> SimpleNamespace:
    """A batch of ``len(x)`` copies of ``graph`` with node attributes ``x[i]``."""
    copies, nodes = x.shape[0], graph.num_nodes
    offsets = torch.arange(copies, device=x.device).repeat_interleave(graph.edge_index.shape[1])
    edge_index = graph.edge_index.repeat(1, copies) + offsets * nodes
    return SimpleNamespace(
        x=x.reshape(copies * nodes, -1),
        edge_index=edge_index,
        edge_attr=graph.edge_attr.repeat(copies, 1),
        batch=torch.arange(copies, device=x.device).repeat_interleave(nodes),
        num_graphs=copies,
    )


@dataclass(frozen=True)
class IGResult:
    """Integrated gradients of one circuit and model."""

    importance: np.ndarray  # per node, signed
    delta: float  # f(x) - f(baseline)
    total: float  # sum of the attributions
    steps: int

    @property
    def error(self) -> float:
        """``e = |Σ attributions - Δf|``."""
        return abs(self.total - self.delta)

    def accepted(self, settings: IGSettings) -> bool:
        """Completeness criterion (module docstring)."""
        relative = self.error / abs(self.delta) if self.delta != 0 else float("inf")
        return relative <= settings.relative_error or self.error <= settings.absolute_error


def integrated_gradients(gnn: FinalGNN, graph: Data, target: int, steps: int) -> IGResult:
    """Integrated gradients of the logit of ``target`` (module docstring)."""
    graph = graph.to(gnn.device)
    x = graph.x.float()
    baseline = torch.zeros_like(x)
    alphas = (torch.arange(steps, dtype=torch.float32, device=gnn.device) + 0.5) / steps
    chunk = max(1, gnn.node_budget // max(1, graph.num_nodes))
    gradient_sum = torch.zeros_like(x)
    for start in range(0, steps, chunk):
        part = alphas[start : start + chunk]
        inputs = baseline + part[:, None, None] * (x - baseline)
        inputs.requires_grad_(True)
        logits = gnn.model(_replicas(graph, inputs)).algoritmo[:, target].sum()
        (gradient,) = torch.autograd.grad(logits, inputs)
        gradient_sum += gradient.sum(dim=0)
    attributions = (x - baseline) * gradient_sum / steps
    with torch.no_grad():
        ends = _replicas(graph, torch.stack([x, baseline]))
        values = gnn.model(ends).algoritmo[:, target]
    return IGResult(
        importance=attributions.sum(dim=1).double().cpu().numpy(),
        delta=float(values[0] - values[1]),
        total=float(attributions.double().sum()),
        steps=steps,
    )


def explain_ig(
    gnn: FinalGNN, graph: Data, target: int, settings: IGSettings
) -> tuple[IGResult, bool]:
    """IG with ``pasos``; if it fails the criterion, again with ``pasos_reintento``. Returns
    the last result and whether it is accepted."""
    result = integrated_gradients(gnn, graph, target, settings.steps)
    if result.accepted(settings):
        return result, True
    result = integrated_gradients(gnn, graph, target, settings.retry_steps)
    return result, result.accepted(settings)


class _AlgorithmLogits(nn.Module):
    """The algorithm head as ``f(x, edge_index, edge_attr, batch)`` for PyG's explainers."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, edge_attr, batch):  # noqa: ANN001, ANN201
        inputs = SimpleNamespace(
            x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch, num_graphs=1
        )
        return self.model(inputs).algoritmo


def gnnexplainer(
    gnn: FinalGNN, graph: Data, target: int, settings: ExplainerSettings, key: str
) -> np.ndarray:
    """Node mask of GNNExplainer for the logit of ``target`` (module docstring)."""
    from torch_geometric.explain import Explainer, GNNExplainer

    graph = graph.to(gnn.device)
    explainer = Explainer(
        model=_AlgorithmLogits(gnn.model),
        algorithm=GNNExplainer(epochs=settings.epochs, lr=settings.learning_rate),
        explanation_type="phenomenon",
        node_mask_type="object",
        edge_mask_type=None,
        model_config={
            "mode": "multiclass_classification",
            "task_level": "graph",
            "return_type": "raw",
        },
    )
    torch.manual_seed(derive_seed(gnn.seed, "gnnexplainer", key))
    batch = torch.zeros(graph.num_nodes, dtype=torch.long, device=gnn.device)
    with torch.enable_grad():
        explanation = explainer(
            graph.x.float(),
            graph.edge_index,
            target=torch.tensor([target], device=gnn.device),
            edge_attr=graph.edge_attr,
            batch=batch,
        )
    return explanation.node_mask[:, 0].double().cpu().numpy()


@torch.no_grad()
def _logit(gnn: FinalGNN, graph: Data, target: int) -> float:
    graph = gnn.transform(graph).to(gnn.device)
    inputs = SimpleNamespace(
        x=graph.x.float(),
        edge_index=graph.edge_index,
        edge_attr=graph.edge_attr,
        batch=torch.zeros(graph.num_nodes, dtype=torch.long, device=gnn.device),
        num_graphs=1,
    )
    return float(gnn.model(inputs).algoritmo[0, target])


def occlusion(
    gnn: FinalGNN, gates: list[GateRecord], num_qubits: int, labels: list[str], target: int
) -> dict[str, float]:
    """Drop of the logit of ``target`` when each F7 block is removed (module docstring)."""
    full = _logit(gnn, dag_graph(gates, num_qubits), target)
    drops = {}
    for block in dict.fromkeys(labels):
        kept = [gate for gate, label in zip(gates, labels, strict=True) if label != block]
        drops[block] = (
            full - _logit(gnn, dag_graph(kept, num_qubits), target) if kept else float("nan")
        )
    return drops


@torch.no_grad()
def infer_heads(gnn: FinalGNN, graphs: list[Data]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Algorithm logits, family logits and summary vectors of ``graphs`` (transformed)."""
    logits, families, vectors = [], [], []
    batch: list[Data] = []
    nodes = 0

    def flush() -> None:
        output = gnn.model(Batch.from_data_list(batch).to(gnn.device), trazas=True)
        logits.append(output.algoritmo.double().cpu())
        families.append(output.familia.double().cpu())
        vectors.append(output.trazas["resumen"].double().cpu())

    for graph in graphs:
        if batch and nodes + graph.num_nodes > gnn.node_budget:
            flush()
            batch, nodes = [], 0
        batch.append(graph)
        nodes += graph.num_nodes
    if batch:
        flush()
    return (
        torch.cat(logits).numpy(),
        torch.cat(families).numpy(),
        torch.cat(vectors).numpy(),
    )


def infer(gnn: FinalGNN, graphs: list[Data]) -> tuple[np.ndarray, np.ndarray]:
    """Algorithm logits and summary vectors of ``graphs`` (transformed), in order."""
    logits, _, vectors = infer_heads(gnn, graphs)
    return logits, vectors
