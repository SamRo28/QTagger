"""Gate signatures of the patterns of Shen et al. (pre-registration, sec. 5.2, amendment 1).

The original (F1) circuit is taken apart without losing track of the canonical gates (F4
nodes): every top-level instruction (the F7 level) is expanded through its Qiskit definitions
into **leaves**, gates of Qiskit's standard library (``mcx`` and ``mcphase`` kept whole, also
when QPY stores them as custom gates named ``mcx_<suffix>``, as in our oracles); each leaf is
transpiled alone, on a circuit of its own qubits, to the canonical basis
(``optimization_level=0``) and its gates are
matched to the stored canonical gates by following the sequence of gates of every qubit (the
transpiler may write the gates of a composite instruction in another topological order, but
the sequence on each qubit is the same); every gate must match in name, qubits and angle, so
the two circuits are checked to have the same dependency graph, and every leaf owns a known
set of F4 nodes. Qiskit may synthesise a multi-controlled gate differently inside a composite
instruction (it can borrow the other qubits of the instruction as ancillas); when the leaves of
a top-level instruction do not give its stored gates, that instruction is transpiled whole, as
it was when the canonical circuit was stored, and becomes a single leaf and a single piece
(:attr:`Decomposition.whole` counts them; in val of ``abierto`` only the MQT Grover operator
``Q``). A signature marks leaves (or one-level pieces) and, through them,
F4 nodes.

* **CE:** a leaf that creates superposition (``h``, or ``ry``, ``rx`` or ``u`` whose rotation
  angle is not a multiple of π) followed on that qubit (the next leaf acting on it) by an
  entangling leaf of two or more qubits acting on it (any such gate but ``swap``); both
  leaves are marked.
* **US:** ``h`` on every qubit of a quantum register of the circuit. Composite instructions
  (``qft``, ``Q``, ``hadamard_inicial``...) are looked into one level down; the first ``h`` of
  every qubit of such a register is marked.
* **AE:** gates whose F7 label is ``ry``. **QPE:** F7 labels ``c-unitary``, ``qft_dg`` or
  ``cp``. (Unchanged by the amendment.)
* **UNC:** Alg. 2 of Shen et al. (p. 4) on the ASAP layers of the leaves: a window of ``i``
  layers (``i`` = 1 … ⌊m/2⌋) is matched if some later window of ``i`` layers is its inverse
  (layers in reverse order, every leaf replaced by its Qiskit ``inverse()``; leaves compared
  by name, qubits and parameters rounded to 1e-9). Every matched window, on both sides, is
  marked. As in the article this is very permissive: a layer of self-inverse gates repeated
  later already matches. Layers get exact integer codes; windows of codes are compared by a
  double polynomial hash (two primes near 1e9, so a false match has a probability of about
  1e-18 per comparison); :func:`inverse_subcircuits` is the direct comparison, used by the
  tests to check it.

BE and AMP have no signature (no class expects them).
"""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qcclass.formatos.comun import GateRecord

ATOMIC = ("mcx", "mcphase")  # multi-controlled gates kept whole (not standard in Qiskit)
SUPERPOSING_ROTATIONS = ("ry", "rx", "u")
NOT_ENTANGLING = ("swap",)
QPE_LABELS = ("c-unitary", "qft_dg", "cp")
SIGNATURES = ("US", "CE", "AE", "QPE", "UNC")
DIGITS = 9
_MODULI = (1_000_000_007, 998_244_353)
_BASE = 1_000_003


@dataclass(frozen=True)
class Leaf:
    """A standard gate of the expanded circuit and its F4 nodes."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]
    inverse: tuple
    nodes: tuple[int, ...]

    @property
    def key(self) -> tuple:
        """``(name, qubits, params)``."""
        return (self.name, self.qubits, self.params)


@dataclass(frozen=True)
class Piece:
    """A one-level piece of a top-level instruction and its F4 nodes."""

    name: str
    qubits: tuple[int, ...]
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class Decomposition:
    """Leaves and one-level pieces of a circuit, and its quantum registers."""

    leaves: list[Leaf]
    pieces: list[Piece]
    registers: list[tuple[int, ...]]
    num_gates: int
    whole: int = 0  # top-level instructions kept as one leaf (module docstring)


def _numbers(params: Sequence) -> tuple[float, ...]:
    values = []
    for param in params:
        try:
            values.append(round(float(param), DIGITS) + 0.0)
        except (TypeError, ValueError):
            continue
    return tuple(values)


def _is_leaf(operation) -> bool:  # noqa: ANN001
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return (
        operation.name in get_standard_gate_name_mapping()
        or _atomic(operation.name) is not None
        or operation.definition is None
    )


def _atomic(name: str) -> str | None:
    """``mcx`` or ``mcphase`` for the multi-controlled gates (any QPY suffix), else None."""
    for base in ATOMIC:
        if name == base or name.startswith(base + "_"):
            return base
    return None


def _leaf_name(name: str) -> str:
    return _atomic(name) or name


def _parts(operation, qubits: tuple[int, ...]) -> list[tuple]:  # noqa: ANN001
    """``(operation, qubits)`` one level down (the operation itself if it is a leaf)."""
    if _is_leaf(operation):
        return [(operation, qubits)]
    definition = operation.definition
    return [
        (inner.operation, tuple(qubits[definition.find_bit(q).index] for q in inner.qubits))
        for inner in definition.data
    ]


def _expand(operation, qubits: tuple[int, ...]) -> list[tuple]:  # noqa: ANN001
    """``(operation, qubits)`` of the leaves of an operation."""
    if _is_leaf(operation):
        return [(operation, qubits)]
    return [leaf for part in _parts(operation, qubits) for leaf in _expand(*part)]


def _canonical(operation, qubits: tuple[int, ...], cache: dict) -> list[GateRecord]:  # noqa: ANN001
    """Canonical gates of one leaf, transpiled alone on a circuit of its own qubits."""
    key = (operation.name, len(qubits), _numbers(operation.params))
    if key not in cache:
        cache[key] = _transpiled(operation, tuple(range(len(qubits))), len(qubits))
    return [GateRecord(g.name, tuple(qubits[q] for q in g.qubits), g.angle) for g in cache[key]]


def _transpiled(operation, qubits: tuple[int, ...], width: int) -> list[GateRecord]:  # noqa: ANN001
    from qiskit import QuantumCircuit, transpile

    from qcclass.circuitos import CANONICAL_BASIS
    from qcclass.formatos.comun import gate_sequence

    piece = QuantumCircuit(width)
    piece.append(operation, list(qubits))
    flat = transpile(piece, basis_gates=list(CANONICAL_BASIS), optimization_level=0)
    return gate_sequence(flat)


def _make_leaf(operation, qubits: tuple[int, ...], nodes: tuple[int, ...]) -> Leaf:  # noqa: ANN001
    inverse = operation.inverse()
    return Leaf(
        _leaf_name(operation.name),
        qubits,
        _numbers(operation.params),
        (_leaf_name(inverse.name), qubits, _numbers(inverse.params)),
        nodes,
    )


def decompose(original, gates: Sequence[GateRecord], cache: dict | None = None) -> Decomposition:  # noqa: ANN001
    """Leaves and pieces of an original circuit (module docstring).

    Raises:
        ValueError: if the leaves, transpiled one by one, do not give the stored canonical
            gates with the same sequence on every qubit.
    """
    from qcclass.data.normalizar import strip_non_unitary

    cache = {} if cache is None else cache
    body = strip_non_unitary(original, drop_idle_qubits=False)
    matcher = _NodeMatcher(gates)
    leaves: list[Leaf] = []
    pieces: list[Piece] = []
    whole = 0
    for instruction in body.data:
        operation = instruction.operation
        qubits = tuple(body.find_bit(q).index for q in instruction.qubits)
        saved = matcher.save()
        try:
            new_leaves, new_pieces = [], []
            for part, part_qubits in _parts(operation, qubits):
                piece_nodes: list[int] = []
                for leaf, leaf_qubits in _expand(part, part_qubits):
                    nodes = tuple(matcher.take(g) for g in _canonical(leaf, leaf_qubits, cache))
                    piece_nodes += nodes
                    if leaf_qubits:  # not a global phase
                        new_leaves.append(_make_leaf(leaf, leaf_qubits, nodes))
                new_pieces.append(Piece(part.name, part_qubits, tuple(piece_nodes)))
        except ValueError:
            if _is_leaf(operation):
                raise
            matcher.restore(saved)
            nodes = tuple(matcher.take(g) for g in _transpiled(operation, qubits, body.num_qubits))
            new_leaves = [_make_leaf(operation, qubits, nodes)]
            new_pieces = [Piece(operation.name, qubits, nodes)]
            whole += 1
        leaves += new_leaves
        pieces += new_pieces
    matcher.finish()
    registers = [tuple(body.find_bit(q).index for q in register) for register in body.qregs]
    return Decomposition(leaves, pieces, registers, len(gates), whole)


class _NodeMatcher:
    """Matches rebuilt gates to the stored ones through the gate sequence of every qubit."""

    def __init__(self, gates: Sequence[GateRecord]) -> None:
        self.gates = list(gates)
        self.queues: dict[int, list[int]] = defaultdict(list)
        for index, gate in enumerate(self.gates):
            for qubit in gate.qubits:
                self.queues[qubit].append(index)
        self.next: dict[int, int] = defaultdict(int)
        self.taken = 0

    def take(self, gate: GateRecord) -> int:
        heads = set()
        for qubit in gate.qubits:
            queue, at = self.queues[qubit], self.next[qubit]
            if at >= len(queue):
                raise ValueError(f"extra gate {gate} on qubit {qubit}")
            heads.add(queue[at])
        if len(heads) != 1:
            raise ValueError(f"{gate} does not match the next gate of each of its qubits")
        (index,) = heads
        stored = self.gates[index]
        same_angle = (gate.angle is None and stored.angle is None) or (
            gate.angle is not None
            and stored.angle is not None
            and abs(gate.angle - stored.angle) < 1e-9
        )
        if stored.name != gate.name or stored.qubits != gate.qubits or not same_angle:
            raise ValueError(f"gate {index} differs: {stored} / {gate}")
        for qubit in gate.qubits:
            self.next[qubit] += 1
        self.taken += 1
        return index

    def save(self) -> tuple[dict, int]:
        return dict(self.next), self.taken

    def restore(self, saved: tuple[dict, int]) -> None:
        self.next = defaultdict(int, saved[0])
        self.taken = saved[1]

    def finish(self) -> None:
        if self.taken != len(self.gates):
            raise ValueError(f"{self.taken} gates rebuilt instead of {len(self.gates)}")


def _superposing(leaf: Leaf) -> bool:
    if leaf.name == "h":
        return True
    if leaf.name in SUPERPOSING_ROTATIONS and leaf.params:
        ratio = leaf.params[0] / math.pi
        return abs(ratio - round(ratio)) > 1e-9
    return False


def creating_entanglement(decomposition: Decomposition) -> np.ndarray:
    """CE signature (module docstring)."""
    mask = np.zeros(decomposition.num_gates, dtype=bool)
    by_qubit: dict[int, list[Leaf]] = defaultdict(list)
    for leaf in decomposition.leaves:
        for qubit in leaf.qubits:
            by_qubit[qubit].append(leaf)
    for sequence in by_qubit.values():
        for first, second in zip(sequence, sequence[1:], strict=False):
            entangling = len(second.qubits) >= 2 and second.name not in NOT_ENTANGLING
            if entangling and _superposing(first):
                mask[list(first.nodes)] = True
                mask[list(second.nodes)] = True
    return mask


def uniform_superposition(decomposition: Decomposition) -> np.ndarray:
    """US signature (module docstring)."""
    mask = np.zeros(decomposition.num_gates, dtype=bool)
    first_h: dict[int, Piece] = {}
    for piece in decomposition.pieces:
        if piece.name == "h" and len(piece.qubits) == 1:
            first_h.setdefault(piece.qubits[0], piece)
    for register in decomposition.registers:
        if register and all(q in first_h for q in register):
            for qubit in register:
                mask[list(first_h[qubit].nodes)] = True
    return mask


def label_set(labels: Sequence[str], names: Sequence[str]) -> np.ndarray:
    """Gates whose F7 label is one of ``names`` (AE, QPE)."""
    return np.isin(np.asarray(labels, dtype=object), list(names))


def _layers(qubit_sets: Sequence[tuple[int, ...]]) -> list[int]:
    last: dict[int, int] = {}
    layers = []
    for qubits in qubit_sets:
        layer = 1 + max((last.get(q, -1) for q in qubits), default=-1)
        for q in qubits:
            last[q] = layer
        layers.append(layer)
    return layers


def layer_codes(leaves: Sequence[Leaf]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """ASAP layer of every leaf, and exact integer codes of every layer and of its inverse
    (equal codes = equal sets of leaves)."""
    layers = _layers([leaf.qubits for leaf in leaves])
    depth = max(layers) + 1 if layers else 0
    forward: list[list[tuple]] = [[] for _ in range(depth)]
    backward: list[list[tuple]] = [[] for _ in range(depth)]
    for layer, leaf in zip(layers, leaves, strict=True):
        forward[layer].append(leaf.key)
        backward[layer].append(leaf.inverse)
    codes: dict[tuple, int] = {}

    def code(keys: list[tuple]) -> int:
        return codes.setdefault(tuple(sorted(keys, key=repr)), len(codes) + 1)

    plain = np.array([code(keys) for keys in forward], dtype=np.int64)
    inverted = np.array([code(keys) for keys in backward], dtype=np.int64)
    return layers, plain, inverted


def _prefix(values: np.ndarray, modulus: int) -> np.ndarray:
    prefix = np.zeros(len(values) + 1, dtype=np.int64)
    for i, value in enumerate(values.tolist()):
        prefix[i + 1] = (int(prefix[i]) * _BASE + value) % modulus
    return prefix


def _windows(prefixes: list[np.ndarray], size: int) -> np.ndarray:
    """One int64 key per window of ``size`` values (both hashes combined)."""
    parts = []
    for prefix, modulus in zip(prefixes, _MODULI, strict=True):
        power = pow(_BASE, size, modulus)
        n = len(prefix) - 1
        parts.append((prefix[size:] - prefix[: n - size + 1] * power % modulus) % modulus)
    return parts[0] * _MODULI[1] + parts[1]


def matched_layers(plain: np.ndarray, inverted: np.ndarray) -> np.ndarray:
    """Layers inside a window matched by Alg. 2, on either side (module docstring)."""
    depth = len(plain)
    marks = np.zeros(depth + 1, dtype=np.int64)  # difference array over layers
    forward_prefixes = [_prefix(plain, m) for m in _MODULI]
    backward_prefixes = [_prefix(inverted[::-1], m) for m in _MODULI]
    for size in range(1, depth // 2 + 1):
        count = depth - size + 1
        later = _windows(forward_prefixes, size)  # window starting at b
        # inverse of the window starting at a: the reversed inverse codes starting at
        # depth - a - size
        wanted = _windows(backward_prefixes, size)[::-1]
        starts = np.arange(count)
        # a window a is matched if the last later window with its key starts at a + size
        order = np.argsort(later, kind="stable")
        ranked = later[order]
        at = np.searchsorted(ranked, wanted, side="right") - 1
        found = (at >= 0) & (ranked[np.maximum(at, 0)] == wanted)
        last_b = np.where(found, order[np.maximum(at, 0)], -1)
        hit_a = starts[found & (last_b >= starts + size)]
        # a window b is matched if the first earlier window wanting its key ends by b
        order = np.argsort(wanted, kind="stable")
        ranked = wanted[order]
        at = np.searchsorted(ranked, later, side="left")
        found = (at < count) & (ranked[np.minimum(at, count - 1)] == later)
        first_a = np.where(found, order[np.minimum(at, count - 1)], depth)
        hit_b = starts[found & (first_a + size <= starts)]
        for hits in (hit_a, hit_b):
            np.add.at(marks, hits, 1)
            np.add.at(marks, hits + size, -1)
    return np.cumsum(marks)[:depth] > 0


def inverse_subcircuits(leaves: Sequence[Leaf]) -> list[tuple[int, int, int]]:
    """Every ``(start, later_start, size)`` of Alg. 2 by direct comparison of the codes."""
    _, plain, inverted = layer_codes(leaves)
    depth = len(plain)
    return [
        (a, b, size)
        for size in range(1, depth // 2 + 1)
        for a in range(depth - 2 * size + 1)
        for b in range(a + size, depth - size + 1)
        if np.array_equal(inverted[a : a + size][::-1], plain[b : b + size])
    ]


def uncompute(decomposition: Decomposition) -> np.ndarray:
    """UNC signature on the F4 nodes (module docstring)."""
    mask = np.zeros(decomposition.num_gates, dtype=bool)
    layers, plain, inverted = layer_codes(decomposition.leaves)
    matched = matched_layers(plain, inverted)
    for leaf, layer in zip(decomposition.leaves, layers, strict=True):
        if matched[layer]:
            mask[list(leaf.nodes)] = True
    return mask


def signatures(decomposition: Decomposition, labels: Sequence[str]) -> dict[str, np.ndarray]:
    """Every signature of one circuit: pattern -> boolean mask over its F4 nodes."""
    return {
        "US": uniform_superposition(decomposition),
        "CE": creating_entanglement(decomposition),
        "AE": label_set(labels, ("ry",)),
        "QPE": label_set(labels, QPE_LABELS),
        "UNC": uncompute(decomposition),
    }
