"""Phase 11b: data contract and provisional export for QTaggerDemo."""

import json
import re
from dataclasses import replace
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from sklearn.decomposition import PCA
from typer.testing import CliRunner

from qcclass.cli import app
from qcclass.demo import esquema as s
from qcclass.demo.desconocidos import Mahalanobis
from qcclass.demo.disposicion import block_extents, blocks_of, check_same_gates, columns
from qcclass.demo.exportar import (
    BINARY_FILE,
    CIRCUIT_FILE,
    Choice,
    Context,
    export_circuit,
    load_demo_config,
    model_info,
)
from qcclass.demo.modelo import TrainedModel, graph_input, integrated_gradients, run_traced
from qcclass.demo.trazas import aligned_pca, read_tensor, write_binary
from qcclass.formatos.comun import gate_sequence
from qcclass.formatos.etiquetas_puerta import labelled_canonical
from qcclass.formatos.grafo_dag import NODE_FEATURES
from qcclass.modelos.aristas import EDGE_DIM, EdgeTransform
from qcclass.modelos.gnn import CircuitGNN, GNNConfig

CLASSES = ("a", "b", "c")
FAMILIES = ("f", "g")


def _validator(model: type) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(s.json_schema(model))


def test_schema_files_are_up_to_date(repo_root: Path) -> None:
    for name, model in s.SCHEMAS.items():
        stored = (repo_root / s.SCHEMA_DIR / name).read_text(encoding="utf-8")
        assert stored == s.schema_text(model), f"run qcclass esquema-demo ({name})"
        jsonschema.Draft202012Validator.check_schema(json.loads(stored))
    assert s.SCHEMA_VERSION == "0.2.0"


def test_any_compatible_version_validates_and_others_do_not() -> None:
    """P1: the schemas accept any 0.2.x and keep the exact version in x-schema-version."""
    for model in s.SCHEMAS.values():
        schema = s.json_schema(model)
        assert schema["x-schema-version"] == "0.2.0"
        pattern = schema["properties"]["schema_version"]["pattern"]
        validator = jsonschema.Draft202012Validator({"type": "string", "pattern": pattern})
        assert validator.is_valid("0.2.0") and validator.is_valid("0.2.17")
        assert not validator.is_valid("0.1.2") and not validator.is_valid("0.3.0")


def _blocky_circuit() -> QuantumCircuit:
    inner = QuantumCircuit(2, name="bloque_a")
    inner.h(0)
    inner.cx(0, 1)
    other = QuantumCircuit(1, name="bloque_b")
    other.rx(0.3, 0)
    circuit = QuantumCircuit(3)
    circuit.append(inner.to_gate(), [0, 2])
    circuit.append(other.to_gate(), [1])
    circuit.append(inner.to_gate(), [1, 2])
    circuit.measure_all()
    return circuit


def test_blocks_reproduce_the_labelled_canonical_circuit() -> None:
    circuit = _blocky_circuit()
    expanded = blocks_of(circuit)
    labelled = labelled_canonical(circuit)
    check_same_gates(gate_sequence(labelled.circuit), expanded.gates)
    names = sorted(name for name, _, _ in expanded.instructions)
    assert names == ["bloque_a", "bloque_a", "bloque_b"]
    names = [expanded.instructions[b][0] for b in expanded.block_of_gate]
    assert names == labelled.labels
    with pytest.raises(ValueError, match="differs"):
        check_same_gates(expanded.gates, expanded.gates[::-1])


def test_columns_first_free_column() -> None:
    gates = [(0,), (2,), (0, 2), (1,)]
    assert columns(gates, 3, span=False) == [0, 0, 1, 0]
    assert columns(gates, 3, span=True) == [0, 0, 1, 2]  # the CX line crosses qubit 1
    assert block_extents([0, 0, 1, 1], [0, 3, 2, 5]) == {0: (0, 3), 1: (2, 5)}


def test_binary_round_trip_and_aligned_projection(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    tensors = {"a": rng.normal(size=(5, 3)), "b": rng.normal(size=7)}
    index = write_binary(tensors, tmp_path / "t.bin")
    assert [e.offset for e in index] == [0, 30]
    assert (tmp_path / "t.bin").stat().st_size == 2 * (15 + 7)
    for entry in index:
        np.testing.assert_allclose(
            read_tensor(tmp_path / "t.bin", entry), tensors[entry.name], rtol=1e-3, atol=1e-3
        )
    base = rng.normal(size=(40, 6)) * np.array([5, 2, 0.1, 0.1, 0.1, 0.1])
    flipped = base.copy()
    flipped[:, 0] *= -1  # PCA of this one has a reflected first axis
    (_, first, _), (_, second, _) = aligned_pca({"x": base, "y": flipped})
    np.testing.assert_allclose(first, second, atol=1e-9)


def test_mahalanobis_threshold_accepts_the_share_asked() -> None:
    rng = np.random.default_rng(1)
    means = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0]], dtype=float)
    labels = rng.integers(0, 3, 600)
    vectors = means[labels] + rng.normal(size=(600, 3))
    labels[:20] = -1  # family-only rows are skipped
    known = means[rng.integers(0, 3, 400)] + rng.normal(size=(400, 3))
    detector = Mahalanobis.fit(vectors, labels, CLASSES, known, 0.95)
    assert np.mean(detector.scores(known) <= detector.threshold) == pytest.approx(0.95, abs=0.01)
    far = np.array([[30.0, 30.0, 30.0]])
    assert detector.scores(far)[0] > detector.threshold
    assert detector.distances(means).argmin(axis=1).tolist() == [0, 1, 2]


def _trained(tmp_path: Path, **changes) -> TrainedModel:
    torch.manual_seed(0)
    config = GNNConfig(
        node_dim=len(NODE_FEATURES),
        edge_dim=EDGE_DIM,
        num_classes=len(CLASSES),
        num_families=len(FAMILIES),
        dim=16,
        capas=2,
        **changes,
    )
    model = CircuitGNN(config).eval()
    describe = model.describe()
    result = {
        "huella": "0123456789abcdef",
        "bloque": 0,
        "dispositivo": "cpu",
        "precision_mixta": "float32",
        "f1_macro_algoritmo": 0.5,
        "f1_macro_familia": 0.6,
        "historial": [],
        "identidad": {"codigo": "abc", "entrenamiento": {"epocas": 1}},
    }
    return TrainedModel(model, result, describe, tmp_path, EdgeTransform("completo"))


def test_integrated_gradients_complete(tmp_path: Path) -> None:
    trained = _trained(tmp_path)
    circuit = blocks_of(_blocky_circuit()).circuit
    graph = graph_input(gate_sequence(circuit), circuit.num_qubits, trained.transform)
    importance, error = integrated_gradients(trained, graph, 1, steps=128)
    assert importance.shape == (graph.num_nodes,)
    assert error < 0.05  # midpoint sum of a ReLU network


@pytest.mark.parametrize("changes", [{}, {"tipo_capa": "gatv2", "nodo_virtual": True}])
def test_circuit_export_is_valid_and_binary_matches_model(
    tmp_path: Path, repo_root: Path, changes: dict
) -> None:
    trained = _trained(tmp_path, **changes)
    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    demo = replace(demo, ig_steps=16, output=tmp_path / "out")
    rng = np.random.default_rng(2)
    pooled = 2 * trained.config.dim
    vectors = rng.normal(size=(60, pooled))
    detector = Mahalanobis.fit(vectors, rng.integers(0, 3, 60), CLASSES, vectors, 0.95)
    context = Context(
        config=None,  # only read for dataset circuits
        demo=demo,
        trained=trained,
        model_info=model_info(trained, demo),
        classes=CLASSES,
        families=FAMILIES,
        detector=detector,
        map_pca=PCA(n_components=2).fit(vectors),
        blocks={},
    )
    generation = s.Generation(
        generator="qiskit.circuit.random.random_circuit",
        num_qubits=3,
        depth=4,
        max_operands=2,
        seed=7,
    )
    choice = Choice("unknown_prueba", "unknown", "test", None, _blocky_circuit(), generation)
    directory = tmp_path / "out" / "prueba"
    export = export_circuit(choice, context, directory)
    assert export.circuit.generation == generation and export.provenance == "validation"
    assert export.explanation_true_class is None  # no true class: nothing to explain towards
    assert list(export.trace.stage_descriptions) == export.trace.stages

    data = json.loads((directory / CIRCUIT_FILE).read_text(encoding="utf-8"))
    _validator(s.CircuitExport).validate(data)
    assert data["provisional"] is True and data["schema_version"] == s.SCHEMA_VERSION
    assert export.canonical.blocks_known
    assert {g.block for g in export.canonical.gates} == {0, 1, 2}
    assert len(export.trace.coordinates) == len(export.trace.stages)

    circuit = blocks_of(_blocky_circuit()).circuit
    graph = graph_input(gate_sequence(circuit), circuit.num_qubits, trained.transform)
    traces = run_traced(trained, graph)
    index = {t.name: t for t in export.trace.tensors}
    for name, expected in (
        ("capa_2", traces["nodos"][2]),
        ("resumen", traces["resumen"][0]),
        ("atributos_entrada", graph.x.numpy()),
    ):
        rebuilt = read_tensor(directory / BINARY_FILE, index[name])
        np.testing.assert_allclose(rebuilt, expected, rtol=2e-3, atol=2e-3)
    assert ("nodo_virtual" in index) == trained.config.nodo_virtual
    if trained.config.tipo_capa == "gatv2":
        assert export.trace.attention is not None


def test_global_example_is_valid(tmp_path: Path, repo_root: Path) -> None:
    trained = _trained(tmp_path)
    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    example = s.GlobalExport(
        provisional=True,
        generated_at="2026-11-26T00:00:00+00:00",
        versions=s.Versions(
            qcclass_commit="0" * 40,
            code_dirty=False,
            dataset="dataset-v1.1",
            dataset_fingerprint="f" * 64,
            libraries={"torch": "2.15.0"},
        ),
        model=model_info(trained, demo),
        classes=[s.ClassInfo(name="a", family="f", status="trainable")],
        families=[s.FamilyInfo(name="f", classes=["a"], algorithms=["a"])],
        gallery=[],
        selection_criteria=["test"],
        reference_map=s.Section(status="pending"),
        confusion=s.Section(status="pending"),
        baseline_ladder=s.Section(status="pending"),
        training_curves=s.Section(status="pending"),
        optuna_history=s.Section(status="pending", note="phase 12"),
        ablations=s.Section(status="pending"),
        decisions=s.Section(status="pending"),
        dataset=s.Section(status="pending"),
        measurements=s.Section(status="pending"),
        phases=s.Section(
            status="available",
            data=[
                s.PhaseInfo(
                    id="12",
                    group="network",
                    name="Búsqueda",
                    status="closed",
                    started="2026-11-25",
                    closed="2026-11-30",
                    closing_commit="2e70659",
                    machines=["rtx3050"],
                    lost_hours=[
                        s.LostHours(
                            machine="rtx3050", hours=17.7, in_compute_hours=True, cause="WSL"
                        )
                    ],
                    metrics=[
                        s.PhaseMetric(
                            key="trial19_alg_f1_cv",
                            name="F1",
                            headline=True,
                            provenance="validation",
                            value=97.91,
                            std=0.61,
                            unit="%",
                            source="x",
                        )
                    ],
                    compute_hours={"rtx3050": 68.0},
                    decision_ids=["D-12-01", "D-12-02"],
                )
            ],
        ),
        levels_example=s.Section(status="pending"),
        training=s.Section(status="pending"),
    )
    _validator(s.GlobalExport).validate(json.loads(example.model_dump_json()))
    bad = json.loads(example.model_dump_json())
    bad["reference_map"]["status"] = "maybe"
    with pytest.raises(jsonschema.ValidationError):
        _validator(s.GlobalExport).validate(bad)
    for path, value in (
        (("phases", "data", 0, "decision_ids", 0), 1),  # a position, not a stable id
        (("phases", "data", 0, "metrics", 0, "provenance"), "test"),
        (("reference_map", "provenance"), "oficial"),
        (("schema_version",), "0.1.2"),
    ):
        broken = json.loads(example.model_dump_json())
        target = broken
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(jsonschema.ValidationError):
            _validator(s.GlobalExport).validate(broken)


def test_export_demo_needs_provisional() -> None:
    result = CliRunner().invoke(app, ["exportar-demo"])
    assert result.exit_code == 1
    assert "--provisional" in result.output


class _Linear(torch.nn.Module):
    """``logit_c = sum_nodes x . w_c``: integrated gradients are exactly ``(x - x') . w``."""

    def __init__(self, weights: torch.Tensor) -> None:
        super().__init__()
        self.weights = torch.nn.Parameter(weights)

    def forward(self, batch, trazas: bool = False):  # noqa: ANN001, ANN201
        from torch_geometric.utils import scatter

        from qcclass.modelos.gnn import GNNOutput

        per_node = batch.x @ self.weights
        logits = scatter(per_node, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum")
        return GNNOutput(logits, torch.zeros(batch.num_graphs, len(FAMILIES)))


@pytest.mark.parametrize("steps", [1, 7, 64])
def test_integrated_gradients_exact_on_a_linear_model(tmp_path: Path, steps: int) -> None:
    torch.manual_seed(3)
    weights = torch.randn(len(NODE_FEATURES), len(CLASSES))
    trained = replace(_trained(tmp_path), model=_Linear(weights).eval())
    circuit = blocks_of(_blocky_circuit()).circuit
    graph = graph_input(gate_sequence(circuit), circuit.num_qubits, trained.transform)
    for target in range(len(CLASSES)):
        importance, error = integrated_gradients(trained, graph, target, steps=steps)
        expected = (graph.x - torch.zeros_like(graph.x)) @ weights[:, target]  # baseline x' = 0
        np.testing.assert_allclose(importance, expected.numpy(), rtol=1e-5, atol=1e-6)
        assert error < 1e-5


def test_demo_reference_is_the_phase_11_reference(repo_root: Path) -> None:
    from qcclass.entrenamiento.gnn import hyperparameter_fingerprint, run_identity
    from qcclass.entrenamiento.gnn_experimento import load_gnn_experiment

    folder = repo_root / "configs" / "experimentos"
    phase11 = load_gnn_experiment(folder / "gnn_referencia.yaml")
    demo = load_gnn_experiment(folder / "demo_referencia.yaml")
    assert demo.mlflow_experiment not in ("gnn_fase11", "gnn_aleatorio_v1")
    assert (demo.model, demo.training, demo.seed) == (phase11.model, phase11.training, phase11.seed)
    identities = [
        run_identity(e.model, e.training, e.seed, device="cpu", micro_nodes=None)
        for e in (phase11, demo)
    ]
    assert hyperparameter_fingerprint(identities[0]) == hyperparameter_fingerprint(identities[1])
    config = load_demo_config(folder / "demo_provisional.yaml", repo_root)
    assert config.experiment.name == "demo_referencia.yaml"
    assert config.family_algorithms == {"oraculos": ("dj", "bv")}
    assert (config.readable_qubits, config.target_gates) == (10, 120)


def test_decision_rows_keep_escaped_pipes(tmp_path: Path) -> None:
    from qcclass.demo.exportar import _decisions

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "DECISIONES.md").write_text(
        "| Fecha | Fase | Decisión | Motivo | Alternativa |\n|---|---|---|---|---|\n"
        "| 2026-11-26 | 11b | `D-11b-01` error \\|a − b\\| | porque | otra |\n",
        encoding="utf-8",
    )
    (row,) = _decisions(tmp_path).data
    assert row.id == "D-11b-01"
    assert (row.phase, row.decision, row.reason, row.alternative) == (
        "11b",
        "error |a − b|",
        "porque",
        "otra",
    )


def test_every_dated_row_of_the_decision_log_has_five_cells(repo_root: Path) -> None:
    """A row with fewer cells is dropped by the parser without a word."""
    from qcclass.demo.decisiones import DECISION_ROW, PIPE

    text = (repo_root / "docs" / "DECISIONES.md").read_text(encoding="utf-8")
    short = [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if (match := DECISION_ROW.match(line)) and len(PIPE.split(match.group(2))) != 4
    ]
    assert short == []


IDS_FROM = "55fbc40"  # the last commit of docs/DECISIONES.md without ids


def test_the_decision_ids_changed_no_decision(repo_root: Path) -> None:
    """The commit that wrote the ids gives back, without them, the log before them byte for
    byte (before that commit exists, the working copy stands for it)."""
    import subprocess

    from qcclass.demo.decisiones import DECISIONS_FILE, strip_ids

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout

    try:
        before = git("show", f"{IDS_FROM}:{DECISIONS_FILE.as_posix()}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("no git history")
    later = git("log", "--reverse", "--format=%H", f"{IDS_FROM}..HEAD", "--", str(DECISIONS_FILE))
    if later.split():
        with_ids = git("show", f"{later.split()[0]}:{DECISIONS_FILE.as_posix()}")
    else:
        with_ids = (repo_root / DECISIONS_FILE).read_text(encoding="utf-8")
    assert with_ids != before
    assert strip_ids(with_ids).encode("utf-8") == before.encode("utf-8")


def test_every_decision_row_has_a_valid_unique_id(repo_root: Path) -> None:
    from qcclass.demo.decisiones import (
        DECISION_ID,
        DECISION_ROW,
        ID_PREFIX,
        PIPE,
        id_phase,
    )

    text = (repo_root / "docs" / "DECISIONES.md").read_text(encoding="utf-8")
    seen: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not (match := DECISION_ROW.match(line)):
            continue
        phase, decision = (c.strip() for c in PIPE.split(match.group(2))[:2])
        prefix = ID_PREFIX.match(decision + " ")
        assert prefix, f"line {number}: a decision row needs its id (`D-<fase>-<nn>`)"
        identifier = prefix.group(1)
        assert DECISION_ID.fullmatch(identifier), f"line {number}: bad id {identifier}"
        assert identifier.split("-")[1] == id_phase(phase), f"line {number}: phase of the id"
        assert identifier not in seen, (
            f"line {number}: {identifier} repeats line {seen.get(identifier)}"
        )
        seen[identifier] = number


def test_ids_are_added_in_order_and_removed_exactly() -> None:
    from qcclass.demo.decisiones import add_ids, strip_ids

    text = (
        "| Fecha | Fase | Decisión | Motivo | Alternativa |\n|---|---|---|---|---|\n"
        "| 2026-11-26 | 11b | a | b | c |\n| 2026-11-26 | — | d \\| e | f | g |\n"
        "| 2026-11-27 | 12 (anotado en la 10) | h | i | j |\n| 2026-11-28 | 11b | k | l | m |\n"
    )
    with_ids = add_ids(text)
    assert "| `D-11b-01` a |" in with_ids and "| `D-11b-02` k |" in with_ids
    assert "| `D-G-01` d \\| e |" in with_ids and "| `D-12-01` h |" in with_ids
    assert strip_ids(with_ids) == text
    with pytest.raises(ValueError, match="already has an id"):
        add_ids(with_ids)


# --------------------------------------------------------------------------------------------
# Phases (schema 0.1.1)
# --------------------------------------------------------------------------------------------


def test_phases_file_of_the_repository(repo_root: Path) -> None:
    from qcclass.demo.fases import PHASE_ORDER, load_phases

    entries = load_phases(repo_root / "docs" / "FASES.yaml", repo_root)
    assert tuple(e.info.id for e in entries) == PHASE_ORDER
    status = {e.info.id: e.info.status for e in entries}
    assert (
        status["13"] == "closed"
        and status["14"] == "closed"
        and status["15"] == "closed"
        and status["16"] == "closed"
        and status["17b"] == "closed"
        and status["18"] == "running"
    )


def _phases_yaml(tmp_path: Path, repo_root: Path, change=None) -> Path:
    import yaml

    data = yaml.safe_load((repo_root / "docs" / "FASES.yaml").read_text(encoding="utf-8"))
    if change:
        change(data["fases"])
    path = tmp_path / "FASES.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_phases_file_rules(tmp_path: Path, repo_root: Path) -> None:
    from qcclass.demo.fases import load_phases

    def invented(phases):
        phases[11]["metricas"] = [  # 11 is phase 10: a figure that is not in its report
            {
                "clave": "x",
                "nombre": "x",
                "procedencia": "validation",
                "valor": 12.345,
                "unidad": "%",
                "archivo": "results/baseline/RESUMEN.md",
            }
        ]

    def not_a_report(phases):
        phases[12]["metricas"] = [
            {
                "clave": "x",
                "nombre": "x",
                "procedencia": "final",
                "valor": 1,
                "unidad": "h",
                "archivo": "docs/DECISIONES.md",
            }
        ]

    def repeated_key(phases):
        phases[12]["metricas"].append({**phases[12]["metricas"][0], "destacada": False})

    def two_headlines(phases):
        for metric in phases[12]["metricas"][:2]:
            metric["destacada"] = True

    def no_provenance(phases):
        del phases[12]["metricas"][0]["procedencia"]

    def wrong_group(phases):
        phases[0]["grupo"] = "network"

    def open_but_closed(phases):
        phases[14].update(estado="running", inicio="2026-12-07", cierre="2026-12-08")

    def swapped(phases):
        phases[10], phases[11] = phases[11], phases[10]

    for change, message in (
        (invented, "is not in"),
        (not_a_report, "not a report"),
        (wrong_group, "group"),
        (open_but_closed, "running phase"),
        (swapped, "order"),
        (repeated_key, "key"),
        (two_headlines, "headline"),
        (no_provenance, "procedencia"),
    ):
        with pytest.raises(ValueError, match=message):
            load_phases(_phases_yaml(tmp_path, repo_root, change), repo_root)


def test_phases_section_hours_and_decisions(tmp_path: Path, repo_root: Path) -> None:
    from types import SimpleNamespace

    from qcclass.demo.fases import load_phases, phases_section, run_hours

    def run(status, start, end, machine, total=None, tags=None):
        metrics = {} if total is None else {"segundos_totales": total}
        return SimpleNamespace(
            info=SimpleNamespace(status=status, start_time=start, end_time=end, run_id="a" * 32),
            data=SimpleNamespace(metrics=metrics, tags={"equipo": machine, **(tags or {})}),
        )

    discarded = {"descartado": "true", "motivo_descarte": "duplicate"}
    runs = {
        "gnn_fase11": [
            run("FINISHED", 0, 3_600_000, "rtx3050"),
            run("FINISHED", 0, 2 * 3_600_000, "m3pro", tags=discarded),  # lost, not counted
        ],
        "gnn_ablaciones": [
            run("FINISHED", 0, 80 * 3_600_000, "rtx3050", total=1800),  # end time moved
            run("RUNNING", 0, None, "rtx3050"),
        ],
    }
    client = SimpleNamespace(
        get_experiment_by_name=lambda name: SimpleNamespace(experiment_id=name),
        search_runs=lambda ids, max_results: runs.get(ids[0], []),
    )
    assert run_hours(runs["gnn_ablaciones"][1]) is None
    entries = load_phases(repo_root / "docs" / "FASES.yaml", repo_root)
    decisions = [
        s.Decision(id="D-12-01", date="d", phase="12", decision="a", reason="b", alternative="c"),
        s.Decision(
            id="D-12-02",
            date="d",
            phase="12 (anotado en la 10)",
            decision="a",
            reason="b",
            alternative="c",
        ),
        s.Decision(id="D-M-01", date="d", phase="M", decision="a", reason="b", alternative="c"),
    ]
    section = phases_section(entries, decisions, client)
    rows = {p.id: p for p in section.data}
    assert rows["11"].compute_hours == {"rtx3050": 1.0}
    assert rows["13"].compute_hours == {"rtx3050": 0.5}
    assert rows["1"].compute_hours is None and rows["10"].compute_hours is None
    assert rows["12"].decision_ids == ["D-12-01", "D-12-02"] and rows["10"].decision_ids == []
    lost = [h for h in rows["11"].lost_hours if h.cause.startswith("discarded")]
    assert [(h.machine, h.hours, h.in_compute_hours) for h in lost] == [("m3pro", 2.0, False)]
    assert "duplicate" in lost[0].cause


# --------------------------------------------------------------------------------------------
# Sections of schema 0.2.0 (P5-P11)
# --------------------------------------------------------------------------------------------


def test_levels_group_is_complete_and_the_smallest() -> None:
    import pandas as pd

    from qcclass.demo.secciones import LEVELS, choose_level_group

    def rows(group, qubits, mapped_gates, levels=LEVELS, variant="c0"):
        return [
            {
                "id": f"{lv}_{group}_{variant}",
                "group_id": group,
                "nivel": lv,
                "variante_comp": variant,
                "n_qubits": qubits,
                "n_puertas": mapped_gates if lv == "mapped" else 5,
            }
            for lv in levels
        ]

    table = pd.DataFrame(
        rows("big", 3, 90)
        + rows("small", 3, 20)
        + rows("missing", 3, 1, levels=LEVELS[:3])  # no mapped level
        + rows("wide", 9, 2)  # too many qubits
        + rows("other", 3, 1, variant="c1")  # another compiler variant
    )
    group = choose_level_group(table, "c0", 6)
    assert list(group["nivel"]) == list(LEVELS) and set(group["group_id"]) == {"small"}
    with pytest.raises(ValueError, match="four levels"):
        choose_level_group(table, "c2", 6)


def test_optuna_trials_are_typed_with_their_intermediate_values(tmp_path: Path) -> None:
    from qcclass.demo.secciones import optuna_trials

    path = tmp_path / "historial.csv"
    path.write_text(
        "intento,estado,equipo,param_dim,f1_algoritmo,f1_familia,f1_bloques,paso_recorte,"
        "inicio,fin,horas,motivo,repite_intento,reencolado_de,mejor_hasta_ahora\n"
        '0,COMPLETE,rtx3050,64,97.5,98.0,"[97.0, 98.0, 97.5, 97.0, 98.0]",,'
        "2026-11-25T23:00:00,2026-11-26T01:00:00,2.0,,,,97.5\n"
        '1,PRUNED,m1pro,128,,,"[90.0]",1000,2026-11-26T00:00:00,2026-11-26T00:30:00,0.5,,,,97.5\n'
        "2,FAIL,rtx3050,64,,,,,2026-11-26T01:00:00,2026-11-26T01:00:00,0.0,techo_tiempo,,0,97.5\n",
        encoding="utf-8",
    )
    trials = optuna_trials(path, {1: {1000: 0.9, 50: 0.88}})
    assert [t.state for t in trials] == ["complete", "pruned", "failed"]
    assert trials[0].block_values == [97.0, 98.0, 97.5, 97.0, 98.0]
    assert trials[1].block_values == [90.0, None, None, None, None]
    assert [(v.step, v.value) for v in trials[1].intermediate] == [(50, 0.88), (1000, 0.9)]
    assert trials[2].fail_reason == "techo_tiempo" and trials[2].requeued_from == 0
    assert trials[0].params == {"dim": 64} and trials[0].fail_reason is None
    path.write_text(path.read_text().replace("techo_tiempo", "otro"), encoding="utf-8")
    with pytest.raises(ValueError, match="failure reason"):
        optuna_trials(path, {})


def test_after_search_reads_what_was_done(tmp_path: Path) -> None:
    from qcclass.demo.secciones import after_search

    models = tmp_path / "modelos.json"
    models.write_text(
        json.dumps(
            {
                "gnn/abierto/s100/modelo.pt": "a",
                "gnn/aleatorio/s100/modelo.pt": "b",
                "gnn/aleatorio/s101/modelo.pt": "c",
                "linea_base/aleatorio/e7/s100.joblib": "d",
            }
        ),
        encoding="utf-8",
    )
    runs = tmp_path / "ejecuciones.csv"
    runs.write_text("variante,protocolo\ncompleto,a\nsin_rol,a\nsin_rol,b\nsin_jk,a\n")
    log = tmp_path / "accesos.log"
    log.write_text(
        "t\tevaluacion_final\tv\th\tabierto\ttest\tejecucion=X\n"
        "t\tevaluacion_final\tv\th\taleatorio\ttest\tejecucion=X (continuación)\n"
        "t\tposterior.A\tv\th\tabierto\ttest\tejecucion=Y\n",
        encoding="utf-8",
    )
    done = after_search(models, ["abierto"], runs, log)
    assert done.final_seeds == [100, 101]
    assert done.final_training == {"abierto": "train", "aleatorio": "train + val"}
    assert done.test_evaluations == 1  # a continuation is the same evaluation
    assert done.ablations == ["sin_jk", "sin_rol"]


def test_machines_carry_no_address_user_or_path(repo_root: Path) -> None:
    from qcclass.demo.secciones import machines, workers

    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    fleet = machines(demo.machines)
    assert [m.id for m in fleet] == ["m3pro", "rtx3050", "m1pro"]
    text = json.dumps([m.model_dump() for m in fleet])
    assert not re.search(r"\d+\.\d+\.\d+\.\d+|/Users/|/home/|@|samuel", text, re.IGNORECASE)
    trial = s.OptunaTrial(
        number=0,
        state="complete",
        fail_reason=None,
        machine="nope",
        started_at=None,
        finished_at=None,
        hours=None,
        params={},
        value=None,
        value_family=None,
        block_values=[None] * 5,
        intermediate=[],
        duplicate_of=None,
        requeued_from=None,
        best_so_far=None,
    )
    with pytest.raises(ValueError, match="not in equipos"):
        workers([trial], fleet, "float32")


def test_stage_descriptions_follow_the_forward_pass() -> None:
    from types import SimpleNamespace

    from qcclass.demo.modelo import stage_descriptions

    config = SimpleNamespace(tipo_capa="gine", nodo_virtual=True, capas=2)
    stages = ["atributos_entrada", "entrada", "capa_1", "capa_2", "jumping_knowledge"]
    text = stage_descriptions(config, stages)
    assert list(text) == stages
    assert "after the residual" in text["capa_1"] and "GINEConv" in text["capa_2"]
    assert "capa_1" in text["capa_2"] and "virtual-node" in text["capa_1"]
    with pytest.raises(ValueError, match="no description"):
        stage_descriptions(config, ["capa_3"])
