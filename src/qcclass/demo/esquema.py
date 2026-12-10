"""Data contract with QTaggerDemo: pydantic models of the exported files (schema 0.2.2).

Three kinds of files, each with its JSON Schema in ``esquema/demo/`` (written by
:func:`write_schemas`, ``qcclass esquema-demo``):

* ``circuito.schema.json`` (:class:`CircuitExport`): one file per gallery circuit, with the
  whole path of the laboratory: the F1 circuit with its blocks, the flattened F2 circuit, the
  F4 graph, the model traces (in a binary file), the prediction, the explanation and the
  unknown check.
* ``global.schema.json`` (:class:`GlobalExport`): classes, families, the 2D reference map,
  confusion matrices, baseline ladder, training curves, Optuna history, ablations, decisions,
  dataset statistics, measurements, versions and the phases of the project.
* ``codigo.schema.json`` (:class:`CodeExport`): the explained map of the ``qcclass`` package
  (``qcclass exportar-codigo``): nodes, edges, CLI commands, the code of each closed phase, a
  fixed layout of the modules, the explanations with their state and the guided tours.

Binary traces (``trazas.bin``): float16 little-endian tensors stored one after the other in
row-major order; :class:`TraceTensor` gives the name, byte offset and shape of each one.

Conventions: keys in English; class, family and block names as in the dataset. Every file
carries ``schema_version`` and ``provisional`` (``true`` for the phase 11b export).
Sections of the global file that do not exist yet are :class:`Section` with
``status = "pending"`` and ``data = null``.

Versions: 0.1.0 (phase 11b); 0.1.1 adds, without changing anything else, ``id`` to every
decision and the ``phases`` section (:class:`PhaseInfo`, from ``docs/FASES.yaml``, the MLflow
runs of each phase and the decision log); 0.1.2 adds the code file (``codigo.json``), a new
file that changes nothing in the other two.

0.2.0 (phase 18, the requests P1-P14 of the demo, ``PETICIONES_CONTRATO.md``):

* ``schema_version`` is any ``0.2.x`` (pattern, P1); ``x-schema-version`` stays exact.
* Circuit file: ``circuit.generation`` (P2), ``explanation_true_class`` and the block
  occlusion of phase 16, ``explanation_occlusion`` and ``explanation_occlusion_true_class``
  (P3; blocks only: gate-by-gate occlusion was never validated),
  ``trace.stage_descriptions`` (P4) and ``provenance``.
* Global file: ``levels_example`` (P5), ``training`` (P6-P9, P11), a typed
  ``optuna_history`` (P10), stable decision ids ``D-<phase>-<nn>`` (P12), and per phase
  ``lost_hours`` entries, ``metrics[].key``, ``metrics[].headline`` and
  ``metrics[].provenance`` (P13).
* Code file: decision ids as in the global file, ``removed_nodes`` and ``layout_frames``
  (P14).
* ``provenance`` of every figure: ``final`` (``qcclass evaluar-final``, phase 17),
  ``posterior`` (``results/posterior/`` and the gallery exported with the post-hoc permit) or
  ``validation`` (everything that is not test: search, cross-validation, noise repetitions,
  dev). Sections without figures (decisions, classes, configuration) carry ``null``.

0.2.1 (phase 18, final export; only optional fields, a 0.2.0 reader still works):

* ``model``: ``cv_block`` may be null and ``protocol``, ``seed``, ``trained_on``, ``weights``
  and ``weights_sha256`` describe a final model.
* Circuit file: ``seeds`` (what the 10 final models of the protocol say of it), ``parts``
  (protocol and seeds behind every part), ``original.qasm`` and ``original.drawing``; the
  roles ``class`` and ``reserved`` in the gallery.
* Global file: ``reference_models``, ``final_metrics``, ``comparisons``,
  ``optuna_importance`` and ``posterior_analyses``, read as they are from ``results/``.

0.2.2 (phase 19, live inference: the circuit file is also the answer of ``POST /v1/analyze``;
only additions, a 0.2.1 reader still works on the gallery):

* ``provenance`` ``live``: the prediction of a circuit uploaded to the endpoint, outside any
  evaluation.
* ``live`` (:class:`LiveInfo`): version of the QASM, fingerprint and size of the received file
  (the file itself is not kept), the vote of each final seed and the time of each stage.
* The files that the gallery keeps next to ``circuito.json`` come inside the answer:
  ``trace.binary_base64`` (the binary) and ``original.drawing_svg`` (the SVG drawing).
* What a live circuit does not have is null: ``explanation_occlusion`` (no F7 labels; now
  nullable) and ``unknown.map_position`` (the map is made of test circuits and UMAP only
  approximates a new point; now nullable). ``seeds`` and the true-class parts were already
  nullable. ``selection.role`` ``live`` and ``circuit.source`` ``subido`` name such a circuit.
"""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.2.2"
VERSION_PATTERN = r"^0\.2\.\d+$"  # any compatible version validates (P1)
DATETIME_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:\d{2}|Z)$"
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"  # a calendar day (no time, so no time zone)
DECISION_ID_PATTERN = r"^D-(\d+[a-z]?|M|G)-\d{2}$"  # docs/DECISIONES.md (P12)
SCHEMA_DIR = Path("esquema") / "demo"
CIRCUIT_SCHEMA_FILE = "circuito.schema.json"
GLOBAL_SCHEMA_FILE = "global.schema.json"
CODE_SCHEMA_FILE = "codigo.schema.json"
TRACE_DTYPE = "float16"
TRACE_BYTE_ORDER = "little"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


Provenance = Literal["final", "posterior", "validation", "live"]
PROVENANCE_TEXT = (
    "Origin of the figures: final (qcclass evaluar-final, phase 17), posterior (post-hoc "
    "analyses and the gallery exported with the post-hoc permit), validation (not test) or "
    "live (the prediction of a circuit uploaded to the live endpoint: outside any evaluation)."
)


def _version() -> Any:
    return Field(SCHEMA_VERSION, pattern=VERSION_PATTERN)


# --------------------------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------------------------


class LayerDescription(_Model):
    """One layer of the model (``CircuitGNN.describe``)."""

    name: str
    type: str
    inputs: int
    outputs: int
    parameters: int


class Architecture(_Model):
    """Configuration, layers and parameters of the model."""

    config: dict[str, Any]
    layers: list[LayerDescription]
    parameters: int


class Versions(_Model):
    """Versions behind an export."""

    schema_version: str = _version()
    qcclass_commit: str
    code_dirty: bool
    dataset: str
    dataset_fingerprint: str
    libraries: dict[str, str]


class ModelInfo(_Model):
    """The model that produced the traces, predictions and explanations."""

    name: str
    description: str
    fingerprint: str = Field(description="Fingerprint of the training run (run_identity).")
    training_code: str = Field(description="Version of the training code (source hash).")
    cv_block: int | None = Field(
        description="Cross-validation block held out when training; null for a final model."
    )
    device: str
    precision: str
    epochs: int
    f1_macro_algorithm: float = Field(
        description="Macro F1 on its evaluation set: the held-out block (provisional model) "
        "or the test of its protocol (final model, mean of results/final)."
    )
    f1_macro_family: float
    protocol: str | None = Field(default=None, description="Final model: its protocol.")
    seed: int | None = Field(default=None, description="Final model: its seed.")
    trained_on: str | None = Field(default=None, description="Final model: train or train+val.")
    weights: str | None = Field(
        default=None, description="Final model: its weights file (path in the model package)."
    )
    weights_sha256: str | None = None
    architecture: Architecture
    node_features: list[str]
    edge_features: list[str] = Field(description="Edge attributes the model reads.")
    provenance: Provenance = Field(description=PROVENANCE_TEXT)


class Selection(_Model):
    """Why a circuit is in the gallery."""

    role: Literal["main", "family", "class", "error", "reserved", "unknown", "live"]
    reason: str


# --------------------------------------------------------------------------------------------
# Circuit file
# --------------------------------------------------------------------------------------------


class Generation(_Model):
    """How a circuit that is not in the dataset was generated (P2)."""

    generator: str
    num_qubits: int
    depth: int
    max_operands: int
    seed: int


class CircuitInfo(_Model):
    """Labels and size of the circuit."""

    id: str = Field(description="Dataset id of the canonical circuit (or of the generated one).")
    group_id: str | None
    algorithm: str
    family: str | None
    class_label: str | None = Field(description="Trainable class; null if family only/unknown.")
    level: str
    num_qubits: int
    depth: int
    num_gates: int
    source: Literal["mqt", "propio", "generado", "subido"]
    cv_block: int | None = Field(description="Block of its group (null if generated).")
    canonical_variant: str
    generation: Generation | None = Field(description="Null for the circuits of the dataset.")


class Block(_Model):
    """A top-level instruction of F1 (a block of the circuit)."""

    id: int = Field(description="Index of the instruction in F1.")
    name: str
    qubits: list[int]
    start_column: int
    end_column: int
    num_canonical_gates: int


class Instruction(_Model):
    """An instruction of F1 placed in its drawing column."""

    index: int
    name: str
    qubits: list[int]
    params: list[float]
    column: int
    block: int = Field(description="Id of its block (every F1 instruction is a block).")


class OriginalCircuit(_Model):
    """F1: the circuit as produced by its source, with its blocks."""

    num_columns: int
    instructions: list[Instruction]
    blocks: list[Block]
    qasm: str | None = Field(default=None, description="OpenQASM 3 of the F1 circuit.")
    drawing: str | None = Field(
        default=None, description="SVG drawing of the F1 circuit (file next to circuito.json)."
    )
    drawing_svg: str | None = Field(
        default=None,
        description="The SVG drawing itself; only in the live response, which has no files "
        "next to it (null in the gallery, where `drawing` names the file).",
    )


class CanonicalGate(_Model):
    """A gate of F2; ``node`` is its node index in F4 (the same order)."""

    node: int
    name: Literal["rz", "sx", "x", "cx"]
    qubits: list[int]
    column: int
    angle: float | None
    block: int | None = Field(description="Id of the F1 block it comes from (null if unknown).")


class BlockExtent(_Model):
    """Columns of F2 covered by the gates of one block (to animate the flattening)."""

    block: int
    start_column: int
    end_column: int


class CanonicalCircuit(_Model):
    """F2: the flattened circuit (rz, sx, x, cx)."""

    num_columns: int
    gates: list[CanonicalGate]
    block_extents: list[BlockExtent]
    blocks_known: bool = Field(description="True if every gate knows its F1 block.")


class Edges(_Model):
    """Stored F4 edges ``source -> target`` (time direction), with the roles of the qubit."""

    source: list[int]
    target: list[int]
    roles: list[list[float]] = Field(description="[origen_control, origen_destino, ...]")


class Graph(_Model):
    """F4: gate dependency graph."""

    num_nodes: int
    num_edges: int
    direction: Literal["forward"] = "forward"
    model_uses_reverse_edges: bool = Field(
        description="The model also reads every edge backwards (attribute atras = 1)."
    )
    role_names: list[str]
    edges: Edges
    node_feature_names: list[str]
    node_features_tensor: str = Field(description="Name of the [N, F] tensor in the binary.")


class TraceTensor(_Model):
    """A tensor of ``trazas.bin``."""

    name: str
    offset: int = Field(description="Byte offset in the binary.")
    shape: list[int]


class LayerCoordinates(_Model):
    """2D position of every node in one stage of the model."""

    name: str
    explained_variance: list[float]
    points: list[list[float]] = Field(description="[N][2]")


class AttentionTrace(_Model):
    """Attention weights (GATv2 per layer and/or the pooling gate)."""

    layers: list[dict[str, Any]] | None
    pooling: list[float] | None


class Trace(_Model):
    """Model traces: index of the binary and 2D coordinates per stage."""

    binary: str
    binary_base64: str | None = Field(
        default=None,
        description="Contents of the binary in base64; only in the live response, which has "
        "no files next to it (null in the gallery, where `binary` names the file).",
    )
    dtype: Literal["float16"] = TRACE_DTYPE
    byte_order: Literal["little"] = TRACE_BYTE_ORDER
    tensors: list[TraceTensor]
    stages: list[str] = Field(description="Node stages in order: entrada, capa_1, ..., JK.")
    stage_descriptions: dict[str, str] = Field(
        description="Where each stage is taken in the model (P4), one entry per stage."
    )
    coordinates_method: str
    coordinates: list[LayerCoordinates]
    attention: AttentionTrace | None


class HeadPrediction(_Model):
    """Probabilities of one head."""

    classes: list[str]
    probabilities: list[float]
    predicted: str
    true: str | None
    correct: bool | None


class Prediction(_Model):
    """Both heads."""

    algorithm: HeadPrediction
    family: HeadPrediction


class Importance(_Model):
    """Mean and standard deviation over models (``std`` null with a single model)."""

    mean: list[float]
    std: list[float] | None


class BlockImportance(_Model):
    """Importance of one F1 block.

    * Integrated gradients: the sum of the attributions of its gates (logits).
    * Occlusion (phase 16): ``logit_t(circuit) - logit_t(circuit without the label)``, in
      logits of the target class ``t`` (not probabilities), with the F4 graph rebuilt from the
      remaining gates. Positive: the label supports the class; negative: it argues against
      it. It goes by F7 label: every gate of every block with this ``name`` is removed at
      once, so the blocks that share a name share the value; ``removed_gates`` lists them.
    """

    block: int
    name: str
    mean: float | None = Field(
        description="null only for occlusion when the label covers every gate (no graph left)."
    )
    std: float | None
    removed_gates: list[int] | None = Field(
        default=None,
        description="Occlusion: indices (F2 gates) removed with the label; null otherwise.",
    )


class Explanation(_Model):
    """Importance of every gate (integrated gradients) or block (occlusion) for one class
    (``target_class``)."""

    method: Literal["integrated_gradients", "occlusion"]
    target_class: str
    steps: int | None = Field(description="Integration points; null for occlusion.")
    baseline: str
    num_models: int
    gates: Importance | None = Field(description="null for occlusion (blocks only).")
    blocks: list[BlockImportance]
    completeness_error: float | None = Field(
        description="|sum of attributions - (f(x) - f(baseline))| relative to |f(x) - f(b)|; "
        "null for occlusion."
    )


class ClassDistance(_Model):
    """Mahalanobis distance to one class."""

    class_name: str
    distance: float


class UnknownCheck(_Model):
    """Is the circuit unknown? Distances to the training classes and the threshold."""

    method: str
    reference: str
    distances: list[ClassDistance]
    nearest_class: str
    min_distance: float
    threshold: float
    acceptance: float = Field(description="Share of known validation circuits accepted.")
    verdict: Literal["known", "unknown"]
    map_position: list[float] | None = Field(
        description="[x, y] in the global reference map; null for a live circuit (the map is "
        "built from test circuits and UMAP can only approximate a new point)."
    )


class SeedAgreement(_Model):
    """What the 10 final models of a protocol say of the circuit (saved predictions and
    unknown verdicts of the final evaluation; nothing recomputed)."""

    protocol: str
    seeds: list[int]
    correct: int | None = Field(description="Seeds whose predicted class is the true one.")
    unknown: int | None = Field(description="Seeds whose detector marks it unknown.")
    unknown_protocol: str | None = Field(description="Protocol of the unknown verdicts.")
    source: str


class PartSource(_Model):
    """Which network produced a part of the circuit file."""

    part: str
    protocol: str | None
    seeds: list[int]
    note: str | None = None


class SeedVote(_Model):
    """What one final model says of a live circuit."""

    seed: int
    algorithm: str
    algorithm_probability: float
    family: str
    family_probability: float


class LiveInfo(_Model):
    """What only a circuit uploaded to the live endpoint carries (null in the gallery)."""

    qasm_version: Literal["2", "3"]
    fingerprint: str = Field(description="SHA-256 of the received file (the file is not kept).")
    size_bytes: int
    votes_protocol: str
    reference_seed: int
    votes: list[SeedVote] = Field(description="One per final seed, in seed order.")
    majority_algorithm: str
    agreeing: int = Field(description="Seeds whose algorithm is that of the reference network.")
    timings_ms: dict[str, float] = Field(description="Time of each stage of the request.")


class CircuitExport(_Model):
    """One gallery circuit (``circuito.json``), or the answer for a live circuit."""

    schema_version: str = _version()
    provisional: bool
    provenance: Provenance = Field(description=PROVENANCE_TEXT)
    slug: str
    selection: Selection
    model: ModelInfo
    circuit: CircuitInfo
    original: OriginalCircuit
    canonical: CanonicalCircuit
    graph: Graph
    trace: Trace
    prediction: Prediction
    explanation: Explanation = Field(description="Towards the predicted class.")
    explanation_true_class: Explanation | None = Field(
        description="Towards the true class when the prediction is wrong (P3); null otherwise."
    )
    explanation_occlusion: Explanation | None = Field(
        description="Block occlusion (phase 16) towards the predicted class (P3); null for a "
        "live circuit (it has no F7 labels)."
    )
    explanation_occlusion_true_class: Explanation | None = Field(
        description="Block occlusion towards the true class when the prediction is wrong (P3)."
    )
    unknown: UnknownCheck
    seeds: SeedAgreement | None = Field(
        default=None, description="The 10 final models in context; null for the provisional."
    )
    parts: list[PartSource] = Field(
        default_factory=list, description="Protocol and seeds behind every part."
    )
    live: LiveInfo | None = Field(
        default=None, description="Only for a circuit uploaded to the live endpoint."
    )


# --------------------------------------------------------------------------------------------
# Global file
# --------------------------------------------------------------------------------------------


class Section[T](_Model):
    """A global section: ``available``, ``provisional`` (from the provisional model) or
    ``pending`` (does not exist yet; ``data`` null)."""

    status: Literal["available", "provisional", "pending"]
    note: str | None = None
    provenance: Provenance | None = Field(
        default=None, description=PROVENANCE_TEXT + " Null: a section without results."
    )
    data: T | None = None


class ClassInfo(_Model):
    """A label of the dataset."""

    name: str
    family: str | None
    status: Literal["trainable", "family_only", "reserved", "unknown_without_family"]


class FamilyInfo(_Model):
    """A family and its algorithms."""

    name: str
    classes: list[str]
    algorithms: list[str]


class MapPoint(_Model):
    """A circuit in the 2D reference map."""

    id: str
    x: float
    y: float
    class_label: str | None
    family: str
    predicted: str


class ReferenceMap(_Model):
    """2D projection of the summary vectors of known circuits."""

    method: str
    source: str
    explained_variance: list[float]
    points: list[MapPoint]


class ConfusionMatrix(_Model):
    """Rows = true class, columns = predicted class."""

    labels: list[str]
    matrix: list[list[int]]


class Confusions(_Model):
    """Confusion matrices of both heads."""

    source: str
    algorithm: ConfusionMatrix
    family: ConfusionMatrix


class BaselineRow(_Model):
    """A model of the baseline ladder (cross-validation, never test)."""

    rung: str
    classifier: str
    target: str
    cv_f1_macro: float
    cv_f1_macro_std: float
    oof_f1_macro: float
    oof_f1_macro_ci: list[float]


class TrainingPoint(_Model):
    """An epoch of a training curve."""

    epoch: int
    loss: float
    loss_algorithm: float
    loss_family: float
    learning_rate: float
    f1_macro_algorithm: float | None
    f1_macro_family: float | None


class TrainingCurve(_Model):
    """Training curve of one run."""

    run: str
    points: list[TrainingPoint]


class Decision(_Model):
    """A row of the decision log (docs/DECISIONES.md)."""

    id: str = Field(
        pattern=DECISION_ID_PATTERN,
        description="Stable id written in the log, D-<phase>-<nn> (G: general rows) (P12).",
    )
    date: str = Field(pattern=DATE_PATTERN)
    phase: str
    decision: str
    reason: str
    alternative: str


class DatasetStats(_Model):
    """Counts of the usable canonical circuits."""

    version: str
    circuits: int
    groups: int
    by_level: dict[str, int]
    by_family: dict[str, int]
    by_class: dict[str, int]
    qubits: dict[str, float]
    gates: dict[str, float]


class MachineMeasurement(_Model):
    """Speed of a machine (results/medicion)."""

    name: str
    device: str
    mixed_precision: bool
    seconds_per_epoch: float | None
    hours_per_epoch: float | None


class GalleryEntry(_Model):
    """A circuit file of the export."""

    slug: str
    role: Literal["main", "family", "class", "error", "reserved", "unknown"]
    path: str
    algorithm: str
    family: str | None


class PhaseMetric(_Model):
    """A figure of a phase, copied from one of its reports."""

    key: str = Field(pattern=r"^[a-z0-9_]+$", description="Stable key, for translations (P13).")
    name: str
    headline: bool = Field(description="The main figure of its phase (at most one) (P13).")
    provenance: Provenance = Field(description=PROVENANCE_TEXT)
    value: float
    std: float | None = None
    unit: str
    source: str = Field(description="Report or RESUMEN.md the figure comes from.")


PHASE_GROUPS = ("data", "foundations", "network", "understanding", "verdict", "sharing")


class LostHours(_Model):
    """Hours of one machine lost to an incident or a discarded run (P13)."""

    machine: str
    hours: float
    in_compute_hours: bool = Field(
        description="True if these hours are also inside compute_hours (a run whose wall time "
        "spans the stop); false if compute_hours leaves them out."
    )
    cause: str


class PhaseInfo(_Model):
    """A phase of the project (docs/FASES.yaml)."""

    id: str
    group: Literal["data", "foundations", "network", "understanding", "verdict", "sharing"]
    name: str
    status: Literal["closed", "running", "pending"]
    started: str | None = Field(pattern=DATE_PATTERN, description="Date of its first commit.")
    closed: str | None = Field(pattern=DATE_PATTERN, description="Date of its closing commit.")
    closing_commit: str | None
    machines: list[str]
    lost_hours: list[LostHours]
    metrics: list[PhaseMetric]
    compute_hours: dict[str, float] | None = Field(
        description="Hours of its MLflow runs per machine, without the discarded runs (tag "
        "descartado=true, counted in lost_hours); null if not recorded or not measured."
    )
    compute_hours_note: str | None = Field(
        default=None,
        description="Why compute_hours is null although the phase has MLflow runs (the runs "
        "did not measure its work); the demo draws no bar.",
    )
    decision_ids: list[str] = Field(description="ids of its rows in the decisions section.")


class LevelView(_Model):
    """One circuit of the example group at one level, flattened (F2) and drawn."""

    level: Literal["alg", "indep", "nativegates", "mapped"]
    id: str
    num_qubits: int
    num_gates: int
    depth: int
    gate_counts: dict[str, int]
    canonical: CanonicalCircuit = Field(description="Its F2 view (block null: no F1 blocks).")


class LevelsExample(_Model):
    """A group of train in its four levels, to animate how a circuit changes (P5)."""

    group_id: str
    algorithm: str
    class_label: str | None
    family: str | None
    split: Literal["train"]
    selection: str
    levels: list[LevelView] = Field(min_length=4, max_length=4)


class Objective(_Model):
    metric: str
    aggregation: str
    secondary: list[str]


class Sampler(_Model):
    name: Literal["TPE"]
    n_startup_trials: int
    constant_liar: bool
    seeded_per_worker: bool
    seed: int


class Pruner(_Model):
    name: Literal["median"]
    after_complete_trials: int
    checkpoints: str


class SearchLimits(_Model):
    max_trials: int
    time_limit_hours: float
    skip_if_cannot_finish: bool
    forecast_overhead: float


class Worker(_Model):
    machine: str
    device: str
    precision: str


class SearchSettings(_Model):
    """Configuration of the hyperparameter search (P6)."""

    study: str
    protocol: str
    objective: Objective
    sampler: Sampler
    pruner: Pruner
    limits: SearchLimits
    workers: list[Worker]
    started_at: str = Field(
        pattern=DATETIME_PATTERN, description="Start of its first trial (ISO 8601, offset)."
    )
    deadline: str = Field(
        pattern=DATETIME_PATTERN, description="started_at plus time_limit_hours (ISO 8601)."
    )


class SpaceParameter(_Model):
    """A searched hyperparameter (P7): ``values`` for a choice, ``low``/``high`` for a range."""

    name: str
    kind: Literal["choice", "int_range", "float_range"]
    log: bool
    values: list[Any] | None = None
    low: int | float | None = Field(default=None, description="Integer for int_range.")
    high: int | float | None = Field(default=None, description="Integer for int_range.")


class Schedule(_Model):
    type: Literal["cosine"]
    warmup_fraction: float
    per: Literal["step"]


class EdgeSettings(_Model):
    both_directions: bool
    direction_attribute: bool


class FixedTraining(_Model):
    """What every trial shares (P8)."""

    optimizer: Literal["AdamW"]
    schedule: Schedule
    node_budget: int
    microbatching: bool
    class_weights: bool
    label_smoothing: float
    precision: str
    residual: bool
    normalization: Literal["batch"]
    jumping_knowledge: bool
    attention_heads: int
    edges: EdgeSettings
    loss: str
    evaluate_every_epochs: int


class CrossValidationBlock(_Model):
    block: int
    groups: int
    circuits: int


class CrossValidation(_Model):
    """The blocks of the cross-validation of the search (P9)."""

    n_blocks: int
    stratified_by: str
    grouped_by: str
    seeds_per_block: int
    blocks: list[CrossValidationBlock]


class AfterSearch(_Model):
    """What was done after the search, read from the results (P11)."""

    final_seeds: list[int]
    final_training: dict[str, str] = Field(description="Data of the final GNN per protocol.")
    test_evaluations: int
    ablations: list[str]


class Machine(_Model):
    """A machine of the project by its alias, with no address, user or path (P11)."""

    id: str
    name: str
    memory_gb: float
    gpu_memory_gb: float | None
    device_used: str
    role: str


class TrainingInfo(_Model):
    """How QTagger learns: search, space, fixed settings, blocks, plan after it, machines."""

    search: SearchSettings
    space: list[SpaceParameter]
    fixed: FixedTraining
    cross_validation: CrossValidation
    after_search: AfterSearch
    machines: list[Machine]


class IntermediateValue(_Model):
    step: int
    value: float = Field(description="Algorithm macro F1 (%).")


class OptunaTrial(_Model):
    """A trial of the search (P10).

    ``intermediate``: steps 0-100 are the percentage of block 0 trained (its validation F1
    every few epochs, for the pruner); step ``1000 + b`` is the running mean after block
    ``b``. ``block_values``: the five blocks, null where it did not get.
    """

    number: int
    state: Literal["complete", "pruned", "failed", "running"]
    fail_reason: Literal["techo_tiempo", "divergencia", "error"] | None
    machine: str | None
    started_at: str | None = Field(pattern=DATETIME_PATTERN)
    finished_at: str | None = Field(pattern=DATETIME_PATTERN)
    hours: float | None
    params: dict[str, Any]
    value: float | None = Field(description="Algorithm macro F1 (%), mean of the blocks.")
    value_family: float | None = Field(description="Family macro F1 (%), mean of the blocks.")
    block_values: list[float | None] = Field(
        min_length=5, max_length=5, description="Algorithm macro F1 (%) of every block."
    )
    intermediate: list[IntermediateValue]
    duplicate_of: int | None
    requeued_from: int | None
    best_so_far: float | None


class GlobalExport(_Model):
    """Global views (``global.json``)."""

    schema_version: str = _version()
    provisional: bool
    generated_at: str = Field(pattern=DATETIME_PATTERN)
    versions: Versions
    model: ModelInfo
    classes: list[ClassInfo]
    families: list[FamilyInfo]
    gallery: list[GalleryEntry]
    selection_criteria: list[str]
    reference_map: Section[ReferenceMap]
    confusion: Section[Confusions]
    baseline_ladder: Section[list[BaselineRow]]
    training_curves: Section[list[TrainingCurve]]
    optuna_history: Section[list[OptunaTrial]]
    ablations: Section[list[dict[str, Any]]]
    decisions: Section[list[Decision]]
    dataset: Section[DatasetStats]
    measurements: Section[list[MachineMeasurement]]
    phases: Section[list[PhaseInfo]]
    levels_example: Section[LevelsExample]
    training: Section[TrainingInfo]
    reference_models: list[ModelInfo] = Field(
        default_factory=list, description="Final export: the reference network of each protocol."
    )
    final_metrics: Section[list[dict[str, Any]]] = Field(
        default_factory=lambda: Section(status="pending"),
        description="results/final/metricas.csv as it is.",
    )
    comparisons: Section[list[dict[str, Any]]] = Field(
        default_factory=lambda: Section(status="pending"),
        description="results/final/comparaciones.csv as it is.",
    )
    optuna_importance: Section[list[dict[str, Any]]] = Field(
        default_factory=lambda: Section(status="pending"),
        description="Hyperparameter importance of the search (fANOVA, phase 12 report).",
    )
    posterior_analyses: Section[dict[str, Any]] = Field(
        default_factory=lambda: Section(status="pending"),
        description="results/posterior/<name>/resumen.json of every post-hoc analysis (17b).",
    )


# --------------------------------------------------------------------------------------------
# Code file (codigo.json, since schema 0.1.2; frames and removed nodes since 0.2.0)
# --------------------------------------------------------------------------------------------

CODE_NODE_KINDS = ("package", "module", "class", "function", "method")
EXPLANATION_STATES = ("fresh", "stale", "missing")
# ``see_also``: a scene of the laboratory (1 to 12) or a page of the demo.
SEE_ALSO_PATTERN = r"^(scene:(1[0-2]|[1-9])|page:/[a-z0-9/_-]*)$"


class ModuleExplanation(_Model):
    """Explanation of a package or module, one sentence each.

    ``source_hash`` is the hash of the public part of the file when it was written.
    """

    summary: str
    inputs: str
    outputs: str
    source_hash: str


class ExplainedInput(_Model):
    """One input of a class, function or method."""

    name: str
    text: str


class KeyLine(_Model):
    """A key line of the source, counted from 1 at the first line of ``CodeNode.source``."""

    line: int = Field(ge=1)
    note: str


class MemberExplanation(_Model):
    """Explanation of a public class, function or method.

    ``steps`` in the order in which they happen (3 to 6 for functions and methods, checked by
    the exporter; a class may have none); ``decision_ids`` are ids of the decisions section of
    ``global.json``; ``see_also`` names scenes (``scene:4``) or pages (``page:/story``).
    """

    title: str
    plain: str
    analogy: str | None = None
    steps: list[str] = Field(max_length=6)
    inputs: list[ExplainedInput]
    output: str
    why: str
    decision_ids: list[str] = Field(description="Stable ids (D-<phase>-<nn>) of decisions.")
    key_lines: list[KeyLine] = Field(min_length=2, max_length=4)
    see_also: list[str] = Field(default_factory=list)
    source_hash: str


class PrivateExplanation(_Model):
    """Explanation of a private class, function or method (name starting with ``_``)."""

    title: str
    plain: str
    source_hash: str


class CodeNode(_Model):
    """A package, module, class, function or method of ``src/qcclass/``.

    ``id`` is the dotted name (``qcclass.formatos.grafo_dag.dag_graph``; a method is
    ``module.Class.method``). Lines are those of the file of the working tree; for classes,
    functions and methods they start at the first decorator. ``source`` (classes, functions and
    methods) is that text without the common indentation; ``source_hash`` is the first 16 hex
    digits of the SHA-256 of a normalised text (no trailing spaces, no blank lines at either
    end, no common indentation).

    ``source_hash`` of functions and methods covers their whole code; that of packages,
    modules and classes only their public part (names, signatures and base classes, no
    bodies), so a change inside a function does not make the explanation of its module stale.

    ``born_phase`` is the first closed phase (group of phases sharing a closing commit, named
    by its first phase) that has the node; a module is born with its first class or function,
    a package with the first one anywhere inside it (``null``: only after the last closed
    phase). ``changed_in_phases``: the later groups whose closing commit has another
    ``source_hash``.
    """

    id: str
    kind: Literal["package", "module", "class", "function", "method"]
    name: str
    parent: str | None
    cluster: str
    path: str
    line_start: int
    line_end: int
    lines: int
    public: bool
    signature: str | None
    decorators: list[str]
    source: str | None
    source_hash: str
    external_imports: list[str]
    born_phase: str | None
    changed_in_phases: list[str]
    explanation_status: Literal["fresh", "stale", "missing"]
    explanation: ModuleExplanation | MemberExplanation | PrivateExplanation | None


class CodeEdge(_Model):
    """A relation between two nodes.

    ``import``: module to module (imports inside functions included); ``call``: the innermost
    class, function or method (or the module, at module level) to a class, function or method
    of the package, resolved by name without running anything, so ``approximate`` is true;
    ``inherits``: class to a base class of the package.
    """

    source: str
    target: str
    kind: Literal["import", "call", "inherits"]
    approximate: bool


class CliCommand(_Model):
    """A ``qcclass`` command and the function it runs."""

    name: str
    function: str
    help: str | None


class PhaseCode(_Model):
    """The package at a closing commit (read with ``git``, no checkout).

    ``phases``: the closed phases whose closing commit it is (phases 1 to 4 share one; the
    demo shows them together); ``born_phase`` and ``changed_in_phases`` of the nodes name a
    group by its first phase. ``nodes`` counts the nodes already born; ``added``, ``changed``
    and ``removed`` are node ids against the previous group (a module is born with its first
    class or function, see :class:`CodeNode`).
    """

    phases: list[str] = Field(min_length=1)
    commit: str
    nodes: int
    lines: int
    added: list[str]
    changed: list[str]
    removed: list[str]


class LayoutPoint(_Model):
    """Fixed position of a package or module on the map, in ``[0, 1]`` (``y`` downwards).

    Kept in ``docs/codigo/disposicion.json``: each export only places the modules that are
    not there yet, so the map does not move between phases nor between exports.
    """

    id: str
    x: float
    y: float


class LayoutFrame(_Model):
    """The frame of a top-level package (cluster) on the map: its modules lie inside (P14)."""

    cluster: str
    x0: float
    y0: float
    x1: float
    y1: float


class RemovedNode(_Model):
    """A node of a closed phase that the code no longer has (P14).

    ``place``: the package or module of ``layout`` where to draw it (itself if it was a
    package or module, else the file that held it).
    """

    id: str
    kind: Literal["package", "module", "class", "function", "method"]
    path: str
    cluster: str
    place: str
    born_phase: str
    removed_in_phase: str = Field(description="First group of phases without it.")


class ExplanationTotals(_Model):
    """Explanations by state."""

    fresh: int
    stale: int
    missing: int


class CodeTotals(_Model):
    """Totals of the code file."""

    nodes: dict[str, int]
    public: int
    private: int
    lines: int
    edges: dict[str, int]
    cli_commands: int
    explanations: ExplanationTotals
    explanations_by_kind: dict[str, ExplanationTotals]


class TourStop(_Model):
    """A stop of a guided tour: a node and one sentence."""

    node: str
    text: str


class Tour(_Model):
    """A guided tour through the code."""

    id: str
    title: str
    text: str
    stops: list[TourStop] = Field(min_length=1)


class CodeExport(_Model):
    """The explained code (``codigo.json``)."""

    schema_version: str = _version()
    generated_at: str = Field(pattern=DATETIME_PATTERN)
    qcclass_commit: str
    code_dirty: bool
    package: str
    layout_seed: int
    totals: CodeTotals
    nodes: list[CodeNode]
    edges: list[CodeEdge]
    cli_commands: list[CliCommand]
    phases: list[PhaseCode]
    layout: list[LayoutPoint]
    layout_frames: list[LayoutFrame]
    removed_nodes: list[RemovedNode]
    tours: list[Tour]


SCHEMAS = {
    CIRCUIT_SCHEMA_FILE: CircuitExport,
    GLOBAL_SCHEMA_FILE: GlobalExport,
    CODE_SCHEMA_FILE: CodeExport,
}


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema (draft 2020-12) of a model, with its id and version."""
    schema = model.model_json_schema()
    name = next(k for k, v in SCHEMAS.items() if v is model)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"qtagger/demo/{SCHEMA_VERSION}/{name}",
        "x-schema-version": SCHEMA_VERSION,
        **schema,
    }


def schema_text(model: type[BaseModel]) -> str:
    """Text of a schema file (stable: sorted keys are not used, pydantic order is)."""
    return json.dumps(json_schema(model), indent=2, ensure_ascii=False) + "\n"


def write_schemas(directory: Path) -> list[Path]:
    """Write every schema file to ``directory``; returns the paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, model in SCHEMAS.items():
        path = directory / name
        path.write_text(schema_text(model), encoding="utf-8")
        paths.append(path)
    return paths
