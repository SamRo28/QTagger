"""The analysis of one uploaded circuit, with the final models loaded once.

It does with the uploaded QASM what ``qcclass exportar-demo`` does with a circuit of its gallery
(:func:`qcclass.demo.exportar.build_circuit`): the same flattening (each instruction of the
circuit decomposed with ``transpile`` at optimisation level 0 into ``rz, sx, x, cx`` after
:func:`~qcclass.data.normalizar.strip_non_unitary`, as the ``etiquetada`` variant of the
dataset), the same F4 graph, the same networks and the same traces, importances and unknown
check. The parts, as in the final export (D-18-15):

* prediction and traces: the reference network (seed 100) of ``aleatorio``;
* integrated gradients: mean and deviation over its 10 seeds;
* votes: what each of the 10 seeds predicts;
* unknown check: the detector of the reference network of ``abierto`` (class means and
  covariance of its train vectors, threshold of phase 16).

What a circuit that is not in the dataset does not have is ``null``: the true class, the
explanation towards it, the occlusion by F7 label (its labels do not exist) and the position
in the global map (it is made of test circuits, and UMAP can only approximate a new point).
Nothing here reads the test set nor the unknown circuits.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from qiskit.circuit import QuantumCircuit

from qcclass.circuitos import CANONICAL_BASIS
from qcclass.demo import esquema as s
from qcclass.demo import exportar as ex
from qcclass.demo.disposicion import Expanded, blocks_of
from qcclass.demo.modelo import graph_input, summaries
from qcclass.servicio import errores as e
from qcclass.servicio.configuracion import ServiceSettings
from qcclass.servicio.estado import (
    EXPERIMENT,
    ServiceState,
    load_state,
    save_state,
    training_limits,
)
from qcclass.servicio.qasm import ParsedQasm, check_supported, parse_qasm

logger = logging.getLogger(__name__)

SHORT_FINGERPRINT = 12


@dataclass(frozen=True)
class Limits:
    """The limits of one request (after flattening for the circuit)."""

    max_bytes: int
    max_qubits: int
    max_gates: int
    max_drawing_instructions: int


def _paths(settings: ServiceSettings) -> tuple[Any, Any, Any, Any]:
    """Dataset configuration, splits, export configuration and its ``definitiva`` settings."""
    from qcclass.config import load_dataset_config, load_splits_config
    from qcclass.demo.definitiva import load_final_settings

    config = load_dataset_config(settings.dataset_config)
    splits = load_splits_config(settings.splits_config, config)
    demo = ex.load_demo_config(settings.demo_config, settings.root)
    return config, splits, demo, load_final_settings(demo.raw, settings.root)


def _detector_inputs(final: Any, root: Path) -> tuple[float, float]:
    """Acceptance of phase 16 and tolerance of the threshold, as ``export_final`` reads them."""
    from qcclass.final.configuracion import load_final_evaluation_config
    from qcclass.puesta_a_punto.configuracion import load_tuning_config

    tolerance = load_final_evaluation_config(final.final_evaluation, root).unknowns
    return load_tuning_config(final.tuning).acceptance, tolerance.threshold_tolerance


def state_key(config: Any, final: Any, acceptance: float, tolerance: float) -> dict[str, Any]:
    """What the state depends on: the dataset, the weights of the reference network of the
    unknown check, its acceptance and tolerance, and the phase 16 summary (its threshold)."""
    from qcclass.demo.definitiva import recorded_sha
    from qcclass.puesta_a_punto.ejecutar import SUMMARY_FILE
    from qcclass.puesta_a_punto.ejecutar import output_root as phase16_root
    from qcclass.versionado import file_sha256, read_version

    return {
        "dataset_fingerprint": read_version(config).huella,
        "weights_sha256": recorded_sha(config, final.unknown_protocol, final.reference_seed),
        "acceptance": acceptance,
        "tolerance": tolerance,
        "phase16_summary_sha256": file_sha256(phase16_root(config, False) / SUMMARY_FILE),
    }


def prepare_state(settings: ServiceSettings) -> ServiceState:
    """The state of the service: read from its file if it matches, else built from the dataset
    (about 30 s) and written. Run once before the workers start.

    Raises:
        FinalModelMismatchError: if the refitted detector does not reproduce phase 16.
    """
    from qcclass.demo.definitiva import load_final_model
    from qcclass.final.datos import vocabulary

    config, splits, demo, final = _paths(settings)
    acceptance, tolerance = _detector_inputs(final, settings.root)
    key = state_key(config, final, acceptance, tolerance)
    state = load_state(settings.state_file, key)
    if state is not None:
        return state
    from qcclass.demo.definitiva import reference_detector

    logger.info("building the detector and the limits of the service (needs the dataset)")
    labels = vocabulary(config)
    model = load_final_model(config, labels, final.unknown_protocol, final.reference_seed, None)
    detector, _ = reference_detector(
        config,
        splits,
        model,
        labels,
        acceptance=acceptance,
        tolerance=tolerance,
        experiment=EXPERIMENT,
    )
    known = final.known_protocol
    qubits, gates = training_limits(
        config,
        splits,
        {known: ("train", "val"), final.unknown_protocol: ("train",)},  # as trained (D-15-04)
    )
    state = ServiceState(detector, qubits, gates, key)
    save_state(settings.state_file, state)
    logger.info("service state written: %d qubits, %d gates at most", qubits, gates)
    return state


def limits_of(settings: ServiceSettings, state: ServiceState) -> Limits:
    """The limits: those of the configuration, never above the largest circuit of training."""

    def pick(configured: int | None, seen: int) -> int:
        return seen if configured is None else min(configured, seen)

    return Limits(
        max_bytes=settings.max_bytes,
        max_qubits=pick(settings.max_qubits, state.max_qubits),
        max_gates=pick(settings.max_gates, state.max_gates),
        max_drawing_instructions=settings.max_drawing_instructions,
    )


def live_parts(
    known: str, unknown: str, reference: int, seeds: list[int]
) -> tuple[s.PartSource, ...]:
    """Protocol and seeds behind every part of the answer."""
    return (
        s.PartSource(part="prediction, trace", protocol=known, seeds=[reference]),
        s.PartSource(
            part="explanation",
            protocol=known,
            seeds=seeds,
            note="integrated gradients: mean and deviation over the seeds, towards the class "
            "of the reference network",
        ),
        s.PartSource(
            part="live.votes",
            protocol=known,
            seeds=seeds,
            note="the algorithm and family each seed predicts",
        ),
        s.PartSource(
            part="unknown",
            protocol=unknown,
            seeds=[reference],
            note=f"detector of the reference network of '{unknown}' (a different network than "
            f"the prediction's '{known}' s{reference})",
        ),
    )


class Analyzer:
    """The final models, the detector and the limits, loaded once; :meth:`analyze` is the
    request. Not thread-safe (matplotlib and the models): one analysis at a time."""

    def __init__(self, settings: ServiceSettings) -> None:
        from qcclass.demo.definitiva import (
            final_model_info,
            load_final_model,
            unknown_reference_text,
        )
        from qcclass.entrenamiento.modelos_finales import load_final_config
        from qcclass.final.datos import vocabulary
        from qcclass.versionado import read_version

        torch.set_num_threads(settings.torch_threads)
        config, _, demo, final = _paths(settings)
        acceptance, tolerance = _detector_inputs(final, settings.root)
        key = state_key(config, final, acceptance, tolerance)
        state = load_state(settings.state_file, key)
        if state is None:
            raise RuntimeError(
                f"{settings.state_file} is missing or was built for other data: run "
                "`qcclass servir --preparar` where the dataset is"
            )
        labels = vocabulary(config)
        version = read_version(config)
        self.settings = settings
        self.limits = limits_of(settings, state)
        self.seeds = list(load_final_config(demo.final_models_config, settings.root).gnn_seeds)
        self.known, self.unknown, self.reference = (
            final.known_protocol,
            final.unknown_protocol,
            final.reference_seed,
        )
        self.models = [
            load_final_model(config, labels, self.known, seed, None) for seed in self.seeds
        ]
        reference_model = self.models[self.seeds.index(self.reference)]
        unknown_model = load_final_model(config, labels, self.unknown, self.reference, None)
        summary = json.loads(final.sources["resumen_final"].read_text(encoding="utf-8"))
        self.classes, self.families = labels.classes, labels.families
        self.context = ex.Context(
            config=config,
            demo=demo,
            trained=reference_model.trained,
            model_info=final_model_info(reference_model, summary),
            classes=labels.classes,
            families=labels.families,
            detector=state.detector,
            map_pca=None,
            blocks={},
            provisional=False,
            ensemble=[m.trained for m in self.models],
            unknown_model=unknown_model.trained,
            unknown_reference=unknown_reference_text(self.unknown, self.reference, acceptance),
            map_position=lambda circuit_id, summary_vector: None,  # see the module docstring
            occlusion=False,
        )
        self.parts = live_parts(self.known, self.unknown, self.reference, self.seeds)
        self.info = {
            "known_protocol": self.known,
            "unknown_protocol": self.unknown,
            "reference_seed": self.reference,
            "seeds": self.seeds,
            "dataset": version.nombre,
            "dataset_fingerprint": version.huella,
        }

    # ----------------------------------------------------------------------------------------

    def flatten(self, circuit: QuantumCircuit) -> Expanded:
        """The canonical circuit as the dataset flattens it, checked against the limits.

        Raises:
            ServiceError: too many qubits or gates, no gates, or something the flattening
                does not accept.
        """
        limits = self.limits
        if circuit.num_qubits > limits.max_qubits:
            raise e.error(
                e.CIRCUIT_TOO_LARGE,
                f"The circuit has {circuit.num_qubits} qubits; the networks were trained with "
                f"at most {limits.max_qubits}.",
            )
        check_supported(circuit)
        try:
            expanded = blocks_of(circuit)
        except Exception as exc:  # Qiskit raises several types for what it cannot decompose
            logger.info("flattening failed: %s", type(exc).__name__)
            raise e.error(
                e.UNSUPPORTED_OPERATIONS,
                "The circuit cannot be flattened to rz, sx, x and cx: "
                f"{' '.join(str(exc).split())[:200]}",
            ) from None
        if bad := sorted({g.name for g in expanded.gates} - set(CANONICAL_BASIS)):
            raise e.error(e.UNSUPPORTED_OPERATIONS, f"Flattening left the gates {bad}.")
        if not expanded.gates:
            raise e.error(e.NO_GATES, "The circuit has no gates once flattened.")
        if len(expanded.gates) > limits.max_gates:
            raise e.error(
                e.CIRCUIT_TOO_LARGE,
                f"The circuit has {len(expanded.gates)} gates once flattened; the networks "
                f"were trained with at most {limits.max_gates}.",
            )
        return expanded

    def votes(self, expanded: Expanded, num_qubits: int) -> list[s.SeedVote]:
        """What each final seed of the known protocol predicts."""
        result = []
        with torch.no_grad():
            for seed, model in zip(self.seeds, self.models, strict=True):
                graph = graph_input(expanded.gates, num_qubits, model.trained.transform)
                _, algorithm, family = summaries(model.trained, [graph])
                a, f = int(algorithm[0].argmax()), int(family[0].argmax())
                result.append(
                    s.SeedVote(
                        seed=seed,
                        algorithm=self.classes[a],
                        algorithm_probability=round(float(algorithm[0][a]), 6),
                        family=self.families[f],
                        family_probability=round(float(family[0][f]), 6),
                    )
                )
        return result

    def analyze(self, data: bytes) -> bytes:
        """The JSON (``circuito.schema.json``) of an uploaded OpenQASM file.

        Raises:
            ServiceError: for a file that cannot be analysed (see :mod:`.errores`).
        """
        marks = {"start": time.perf_counter()}
        if not data.strip():
            raise e.error(e.EMPTY_FILE, "The file is empty.")
        if len(data) > self.limits.max_bytes:
            raise e.error(
                e.FILE_TOO_LARGE, f"The file is larger than {self.limits.max_bytes} bytes."
            )
        fingerprint = hashlib.sha256(data).hexdigest()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise e.error(e.INVALID_QASM, "The file is not UTF-8 text.") from None
        parsed: ParsedQasm = parse_qasm(text)
        marks["parsed"] = time.perf_counter()
        expanded = self.flatten(parsed.circuit)
        marks["flattened"] = time.perf_counter()
        votes = self.votes(expanded, parsed.circuit.num_qubits)
        marks["votes"] = time.perf_counter()
        short = fingerprint[:SHORT_FINGERPRINT]
        draw = len(expanded.instructions) <= self.limits.max_drawing_instructions
        choice = ex.Choice(
            slug=f"live_{short}",
            role="live",
            reason=f"circuit uploaded to the live endpoint (OpenQASM {parsed.version}, "
            f"{len(data)} bytes); not part of the dataset nor of any evaluation",
            row=None,
            original=parsed.circuit,
            provenance="live",
            parts=self.parts,
            kind="subido",
            circuit_id=f"subido_{short}",
        )
        built = ex.build_circuit(choice, self.context, inline=True, draw=draw, expanded=expanded)
        marks["built"] = time.perf_counter()
        reference = built.export.prediction.algorithm.predicted
        names = [v.algorithm for v in votes]
        majority = max(sorted(set(names)), key=names.count)
        order = ("start", "parsed", "flattened", "votes", "built")
        timings = {
            name: round((marks[b] - marks[a]) * 1000, 1)
            for name, a, b in (
                ("parse", order[0], order[1]),
                ("flatten", order[1], order[2]),
                ("votes", order[2], order[3]),
                ("trace_and_explanation", order[3], order[4]),
            )
        }
        timings["total"] = round((marks["built"] - marks["start"]) * 1000, 1)
        built.export.live = s.LiveInfo(
            qasm_version=parsed.version,  # type: ignore[arg-type]
            fingerprint=fingerprint,
            size_bytes=len(data),
            votes_protocol=self.known,
            reference_seed=self.reference,
            votes=votes,
            majority_algorithm=majority,
            agreeing=names.count(reference),
            timings_ms=timings,
        )
        logger.info(
            "analysed %s: %d bytes, %d qubits, %d gates, %.0f ms",
            short,
            len(data),
            parsed.circuit.num_qubits,
            len(expanded.gates),
            timings["total"],
        )
        return built.export.model_dump_json().encode("utf-8")


def build_analyzer(settings: ServiceSettings) -> Analyzer:
    """Factory used by the worker processes."""
    return Analyzer(settings)


__all__ = ["Analyzer", "Limits", "build_analyzer", "limits_of", "prepare_state", "state_key"]
