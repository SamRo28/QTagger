"""Important gates and motifs (pre-registration, sec. 5.4 and 5.5).

* :func:`important_gates`: the ``k = max(minimo, ceil(fraccion * n))`` gates of highest
  positive importance of a circuit; gates with importance <= 0 never are (so a circuit can
  have fewer than ``k``). Ties at the boundary are broken by node order.
* :func:`motifs_of`: the connected subgraphs of F4 (edges taken without direction for the
  connection) made only of important gates, with at least ``min_puertas`` gates (a single
  gate is not a subgraph). Each one is identified by its Weisfeiler-Lehman hash
  (``networkx.weisfeiler_lehman_graph_hash``, ``iteraciones_wl`` iterations, on the directed
  F4 subgraph) with node label = gate type plus, for gates with an angle, the interval of
  the angle in ``[0, 2π)`` among ``intervalos_angulo`` equal intervals (π/8 for 16).
* :func:`count_motifs`: per class, in how many circuits each hash appears; the most frequent
  ``por_clase`` (ties by hash, for a fixed order).
* :func:`motif_svg`: drawing of one occurrence as a small circuit (its qubits as wires, its
  gates in ASAP columns).
"""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from qcclass.formatos.comun import GateRecord


def important_gates(importance: np.ndarray, fraction: float, minimum: int) -> np.ndarray:
    """Boolean mask of the important gates (module docstring)."""
    importance = np.asarray(importance, dtype=float)
    k = max(minimum, math.ceil(fraction * len(importance)))
    order = np.argsort(-importance, kind="stable")[:k]
    mask = np.zeros(len(importance), dtype=bool)
    mask[order[importance[order] > 0]] = True
    return mask


def node_label(gate: GateRecord, bins: int) -> str:
    """Gate type plus the angle interval (module docstring)."""
    if gate.angle is None:
        return gate.name
    angle = gate.angle % (2 * math.pi)
    return f"{gate.name}:{min(int(angle // (2 * math.pi / bins)), bins - 1)}"


@dataclass(frozen=True)
class Occurrence:
    """One motif found in one circuit."""

    circuit: str
    hash: str
    nodes: tuple[int, ...]


def motifs_of(
    circuit: str,
    gates: Sequence[GateRecord],
    edge_index: np.ndarray,
    important: np.ndarray,
    *,
    iterations: int,
    bins: int,
    min_gates: int,
) -> list[Occurrence]:
    """Motifs of one circuit (module docstring); ``edge_index`` is the stored F4 one."""
    chosen = set(np.flatnonzero(important).tolist())
    graph = nx.DiGraph()
    graph.add_nodes_from(chosen)
    for u, v in np.asarray(edge_index).T.tolist():
        if u in chosen and v in chosen:
            graph.add_edge(u, v)
    found = []
    for component in nx.weakly_connected_components(graph):
        if len(component) < min_gates:
            continue
        sub = graph.subgraph(component).copy()
        nx.set_node_attributes(sub, {n: node_label(gates[n], bins) for n in sub}, "etiqueta")
        code = nx.weisfeiler_lehman_graph_hash(sub, node_attr="etiqueta", iterations=iterations)
        found.append(Occurrence(circuit, code, tuple(sorted(component))))
    return found


def count_motifs(
    occurrences: Sequence[Occurrence], class_of: dict[str, str], top: int
) -> dict[str, list[tuple[str, int]]]:
    """Most frequent motifs per class: ``(hash, circuits)`` (module docstring)."""
    circuits: dict[str, Counter] = defaultdict(Counter)
    seen = set()
    for occurrence in occurrences:
        key = (occurrence.circuit, occurrence.hash)
        if key not in seen:
            seen.add(key)
            circuits[class_of[occurrence.circuit]][occurrence.hash] += 1
    return {
        name: sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top]
        for name, counter in sorted(circuits.items())
    }


def motif_svg(gates: Sequence[GateRecord], nodes: Sequence[int], bins: int, title: str) -> str:
    """A small circuit drawing of one occurrence (module docstring)."""
    chosen = [gates[n] for n in sorted(nodes)]
    qubits = sorted({q for gate in chosen for q in gate.qubits})
    row = {q: i for i, q in enumerate(qubits)}
    free = [0] * len(qubits)
    columns = []
    for gate in chosen:
        span = range(min(row[q] for q in gate.qubits), max(row[q] for q in gate.qubits) + 1)
        column = max(free[r] for r in span)
        for r in span:
            free[r] = column + 1
        columns.append(column)
    step, top, left = 56, 40, 60
    width = left + step * (max(columns, default=0) + 1) + 20
    height = top + step * len(qubits)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="sans-serif" font-size="11">',
        f'<text x="8" y="18" font-size="12">{_escape(title)}</text>',
    ]
    for q, r in row.items():
        y = top + step * r + step / 2
        parts.append(f'<line x1="{left - 10}" y1="{y}" x2="{width - 10}" y2="{y}" stroke="#888"/>')
        parts.append(f'<text x="8" y="{y + 4}">q{q}</text>')
    for gate, column in zip(chosen, columns, strict=True):
        x = left + step * column + step / 2
        ys = [top + step * row[q] + step / 2 for q in gate.qubits]
        if gate.name == "cx":
            control, target = ys
            parts.append(f'<line x1="{x}" y1="{control}" x2="{x}" y2="{target}" stroke="#222"/>')
            parts.append(f'<circle cx="{x}" cy="{control}" r="4" fill="#222"/>')
            parts.append(
                f'<circle cx="{x}" cy="{target}" r="9" fill="white" stroke="#222"/>'
                f'<line x1="{x - 9}" y1="{target}" x2="{x + 9}" y2="{target}" stroke="#222"/>'
                f'<line x1="{x}" y1="{target - 9}" x2="{x}" y2="{target + 9}" stroke="#222"/>'
            )
            continue
        label = node_label(gate, bins).replace(":", " ")
        y = ys[0]
        parts.append(
            f'<rect x="{x - 22}" y="{y - 12}" width="44" height="24" fill="white" stroke="#222"/>'
        )
        parts.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle">{_escape(label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
