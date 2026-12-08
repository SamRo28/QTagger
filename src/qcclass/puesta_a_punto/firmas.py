"""Gate signatures of the patterns of Shen et al. (pre-registration, sec. 5.2).

Every signature marks canonical gates (F4 nodes) using the **F7 label** of each gate (the
instruction of the original circuit it comes from), because in the canonical basis an ``h``
is ``rz``·``sx``·``rz`` and could not be recognised otherwise.

* **US:** gates labelled ``h`` or ``hadamard_inicial`` before the first two-qubit gate of
  their qubit, only if every active qubit has one.
* **CE:** a gate labelled ``h`` followed on its qubit (the next gate with another label) by a
  ``cx`` or ``cz`` gate whose control is that qubit (Fig. 1 of Shen et al.); the gates of
  both are marked.
* **AE:** gates labelled ``ry``.
* **QPE:** gates of the blocks ``c-unitary`` or ``qft_dg`` (``ae``) or labelled ``cp``
  (``qpeexact``, ``qpeinexact``); applied to every class alike.
* **UNC:** gates of a subcircuit followed by its inverse, with the detector of Shen et al.
  (Alg. 2, p. 4) on the original circuit's instructions (the F7 level): the instructions are
  grouped in ASAP layers; for every size ``i`` of 1 to ⌊m/2⌋ layers, a subcircuit of ``i``
  consecutive layers is matched if some later subcircuit of ``i`` consecutive layers is its
  inverse (Qiskit's ``inverse()``: the layers in reverse order, every instruction inverted,
  compared by name, qubits and parameters rounded to 1e-9). Alg. 2 only answers yes or no;
  the signature keeps every matched pair, and its gates are those of both subcircuits.

BE and AMP have no signature (no class expects them).
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from qcclass.formatos.comun import GateRecord

HADAMARD_LABELS = ("h", "hadamard_inicial")
ENTANGLING_LABELS = ("cx", "cz")
QPE_LABELS = ("c-unitary", "qft_dg", "cp")
SIGNATURES = ("US", "CE", "AE", "QPE", "UNC")
DIGITS = 9


def uniform_superposition(gates: Sequence[GateRecord], labels: Sequence[str]) -> np.ndarray:
    """US signature (module docstring)."""
    marked = np.zeros(len(gates), dtype=bool)
    blocked: set[int] = set()
    covered: set[int] = set()
    active = {q for gate in gates for q in gate.qubits}
    for index, (gate, label) in enumerate(zip(gates, labels, strict=True)):
        if len(gate.qubits) > 1:
            blocked.update(gate.qubits)
        elif label in HADAMARD_LABELS and gate.qubits[0] not in blocked:
            marked[index] = True
            covered.add(gate.qubits[0])
    return marked if active and covered == active else np.zeros(len(gates), dtype=bool)


def creating_entanglement(
    gates: Sequence[GateRecord], labels: Sequence[str], block_of_gate: Sequence[int]
) -> np.ndarray:
    """CE signature (module docstring): whole instructions are marked (``block_of_gate``
    gives the instruction of every gate; a ``cz`` is ``h``·``cx``·``h`` in the basis)."""
    instructions: set[int] = set()
    by_qubit: dict[int, list[int]] = defaultdict(list)
    for index, gate in enumerate(gates):
        for qubit in gate.qubits:
            by_qubit[qubit].append(index)
    for qubit, sequence in by_qubit.items():
        run: list[int] = []
        for index in sequence:
            label = labels[index]
            if label == "h":
                run.append(index)
                continue
            if label in ENTANGLING_LABELS and gates[index].name == "cx":
                if run and gates[index].qubits[0] == qubit:
                    instructions.update(block_of_gate[i] for i in run)
                    instructions.add(block_of_gate[index])
                run = []
            elif label in ENTANGLING_LABELS:
                continue  # the h of a cz decomposition on its target: same instruction
            else:
                run = []
    return np.isin(np.asarray(block_of_gate), sorted(instructions))


def label_set(labels: Sequence[str], names: Sequence[str]) -> np.ndarray:
    """Gates whose label is one of ``names`` (AE, QPE)."""
    return np.isin(np.asarray(labels, dtype=object), list(names))


def _key(name: str, qubits: tuple[int, ...], params: Sequence[float]) -> tuple:
    return (name, qubits, tuple(round(float(p), DIGITS) for p in params))


def _layers(qubit_sets: Sequence[tuple[int, ...]]) -> list[int]:
    last: dict[int, int] = {}
    layers = []
    for qubits in qubit_sets:
        layer = 1 + max((last.get(q, -1) for q in qubits), default=-1)
        for q in qubits:
            last[q] = layer
        layers.append(layer)
    return layers


def inverse_subcircuits(
    instructions: Sequence[tuple], inverses: Sequence[tuple]
) -> list[tuple[int, int, int]]:
    """Alg. 2 of Shen et al. on instruction keys (module docstring).

    ``instructions[k]`` and ``inverses[k]`` are ``(name, qubits, params)`` keys of every
    instruction and of its inverse. Returns ``(start, later_start, size)`` in layers of every
    subcircuit followed by its inverse.
    """
    layers = _layers([key[1] for key in instructions])
    depth = max(layers) + 1 if layers else 0
    forward = [[] for _ in range(depth)]
    backward = [[] for _ in range(depth)]
    for layer, key, inverse in zip(layers, instructions, inverses, strict=True):
        forward[layer].append(key)
        backward[layer].append(inverse)
    plain = [hash(tuple(sorted(keys, key=repr))) for keys in forward]
    inverted = [hash(tuple(sorted(keys, key=repr))) for keys in backward]
    matches = []
    for size in range(1, depth // 2 + 1):
        # window [a, a + size) inverted = layers a + size - 1, ..., a, each inverted
        later: dict[tuple, list[int]] = defaultdict(list)
        for b in range(depth - size + 1):
            later[tuple(plain[b : b + size])].append(b)
        for a in range(depth - 2 * size + 1):
            wanted = tuple(inverted[a + size - 1 - k] for k in range(size))
            for b in later.get(wanted, ()):
                if b >= a + size:
                    matches.append((a, b, size))
    return matches


def uncompute(
    instructions: Sequence[tuple], inverses: Sequence[tuple], block_of_gate: Sequence[int]
) -> np.ndarray:
    """UNC signature on the canonical gates (module docstring)."""
    layers = _layers([key[1] for key in instructions])
    marked_layers: set[int] = set()
    for a, b, size in inverse_subcircuits(instructions, inverses):
        marked_layers.update(range(a, a + size))
        marked_layers.update(range(b, b + size))
    marked_instructions = {k for k, layer in enumerate(layers) if layer in marked_layers}
    return np.isin(np.asarray(block_of_gate), sorted(marked_instructions))


def instruction_keys(circuit) -> tuple[list[tuple], list[tuple]]:  # noqa: ANN001
    """``(name, qubits, params)`` of every top-level instruction of an original circuit
    (measurements and barriers removed, as in F7) and of its Qiskit ``inverse()``."""
    from qcclass.data.normalizar import strip_non_unitary

    body = strip_non_unitary(circuit, drop_idle_qubits=False)
    keys, inverses = [], []
    for instruction in body.data:
        qubits = tuple(body.find_bit(q).index for q in instruction.qubits)
        operation = instruction.operation
        keys.append(_key(operation.name, qubits, _numbers(operation.params)))
        inverse = operation.inverse()
        inverses.append(_key(inverse.name, qubits, _numbers(inverse.params)))
    return keys, inverses


def _numbers(params: Sequence) -> list[float]:
    values = []
    for param in params:
        try:
            values.append(float(param))
        except (TypeError, ValueError):
            continue
    return values


def signatures(
    gates: Sequence[GateRecord],
    labels: Sequence[str],
    instructions: Sequence[tuple],
    inverses: Sequence[tuple],
    block_of_gate: Sequence[int],
) -> dict[str, np.ndarray]:
    """Every signature of one circuit: pattern -> boolean mask over its gates."""
    return {
        "US": uniform_superposition(gates, labels),
        "CE": creating_entanglement(gates, labels, block_of_gate),
        "AE": label_set(labels, ("ry",)),
        "QPE": label_set(labels, QPE_LABELS),
        "UNC": uncompute(instructions, inverses, block_of_gate),
    }
