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
    assert s.SCHEMA_VERSION == "0.2.1"


def test_any_compatible_version_validates_and_others_do_not() -> None:
    """P1: the schemas accept any 0.2.x and keep the exact version in x-schema-version."""
    for model in s.SCHEMAS.values():
        schema = s.json_schema(model)
        assert schema["x-schema-version"] == s.SCHEMA_VERSION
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


def _ig(steps: int):
    from qcclass.puesta_a_punto.configuracion import IGSettings

    return IGSettings(
        steps=steps,
        retry_steps=4 * steps,
        relative_error=0.05,
        absolute_error=0.05,
        max_excluded=0.05,
    )


def test_demo_integrated_gradients_are_those_of_phase_16(repo_root: Path) -> None:
    import yaml

    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    tuning = yaml.safe_load(
        (repo_root / "configs/experimentos/puesta_a_punto.yaml").read_text(encoding="utf-8")
    )["gradientes_integrados"]
    assert (demo.ig.steps, demo.ig.retry_steps) == (tuning["pasos"], tuning["pasos_reintento"])
    assert demo.ig.relative_error == tuning["error_relativo"] and demo.ig.steps == 256
    assert demo.ig.absolute_error == tuning["error_absoluto"]


def test_integrated_gradients_complete(tmp_path: Path) -> None:
    trained = _trained(tmp_path)
    circuit = blocks_of(_blocky_circuit()).circuit
    graph = graph_input(gate_sequence(circuit), circuit.num_qubits, trained.transform)
    importance, error, steps = integrated_gradients(trained, graph, 1, _ig(256))
    assert importance.shape == (graph.num_nodes,) and steps in (256, 1024)
    assert error < 0.05  # midpoint sum of a ReLU network


@pytest.mark.parametrize("changes", [{}, {"tipo_capa": "gatv2", "nodo_virtual": True}])
def test_circuit_export_is_valid_and_binary_matches_model(
    tmp_path: Path, repo_root: Path, changes: dict
) -> None:
    trained = _trained(tmp_path, **changes)
    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    demo = replace(demo, ig=_ig(16), output=tmp_path / "out")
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
    occluded = export.explanation_occlusion
    assert occluded.method == "occlusion" and occluded.gates is None
    assert occluded.completeness_error is None and occluded.steps is None
    assert [(b.block, b.name) for b in occluded.blocks] == [
        (b.block, b.name) for b in export.explanation.blocks
    ]
    same = [b for b in occluded.blocks if b.name == "bloque_a"]
    assert len(same) == 2 and same[0].mean == same[1].mean  # one F7 label, removed at once
    expanded = blocks_of(_blocky_circuit())
    labelled = [
        i for i, b in enumerate(expanded.block_of_gate) if expanded.instructions[b][0] == "bloque_a"
    ]
    assert same[0].removed_gates == same[1].removed_gates == labelled  # both blocks' gates
    assert all(b.removed_gates is None for b in export.explanation.blocks)
    assert export.explanation_occlusion_true_class is None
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


def test_export_demo_flag_must_match_its_configuration() -> None:
    """The final configuration refuses --provisional and the provisional one needs it; both
    stop before reading any model or data (no access to test from the tests)."""
    final = CliRunner().invoke(
        app,
        ["exportar-demo", "--provisional", "--experimento", "configs/experimentos/demo_final.yaml"],
    )
    assert final.exit_code == 1 and "drop --provisional" in final.output
    provisional = CliRunner().invoke(
        app, ["exportar-demo", "--experimento", "configs/experimentos/demo_provisional.yaml"]
    )
    assert provisional.exit_code == 1 and "use --provisional" in provisional.output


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
        importance, error, used = integrated_gradients(trained, graph, target, _ig(steps))
        assert used == steps  # exact: no retry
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
                "procedencia": "validation",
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
        s.Decision(
            id="D-12-01", date="2026-11-25", phase="12", decision="a", reason="b", alternative="c"
        ),
        s.Decision(
            id="D-12-02",
            date="2026-11-25",
            phase="12 (anotado en la 10)",
            decision="a",
            reason="b",
            alternative="c",
        ),
        s.Decision(
            id="D-M-01", date="2026-11-25", phase="M", decision="a", reason="b", alternative="c"
        ),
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


def test_levels_group_is_readable_and_routed() -> None:
    import pandas as pd

    from qcclass.demo.secciones import LEVELS, LevelRule, choose_level_group

    def rows(group, qubits, gates, swaps=0, variant="c0", levels=LEVELS):
        return [
            {
                "id": f"{lv}_{group}_{variant}",
                "group_id": group,
                "nivel": lv,
                "variante_comp": variant,
                "n_qubits": qubits,
                "n_puertas": g,
                "two": 10 + (swaps if lv == "mapped" else 0),
            }
            for lv, g in zip(levels, gates, strict=False)
        ]

    table = pd.DataFrame(
        rows("near", 6, (82, 82, 106, 125), swaps=7)  # routed, 5 from the target
        + rows("far", 4, (35, 41, 59, 76), swaps=3)  # routed, 44 from the target
        + rows("deeper", 4, (73, 73, 84, 120))  # closest, but no two-qubit gate added
        + rows("tiny", 2, (10, 10, 14, 30), swaps=3)  # below the readable range
        + rows("wide", 12, (100, 100, 100, 120), swaps=3)  # too many qubits
        + rows("missing", 4, (100, 100, 100), levels=LEVELS[:3])  # no mapped level
        + rows("other", 4, (100, 100, 100, 120), swaps=3, variant="c1")  # another variant
    )
    rule = LevelRule("c0", 10, 30, 400, 120)
    two = lambda row: int(row["two"])  # noqa: E731
    group = choose_level_group(table, rule, two)
    assert list(group["nivel"]) == list(LEVELS) and set(group["group_id"]) == {"near"}
    assert set(choose_level_group(table[table["group_id"] != "near"], rule, two)["group_id"]) == {
        "far"
    }
    with pytest.raises(ValueError, match="four levels"):
        choose_level_group(table, replace(rule, variant="c2"), two)
    assert "30-400 gates" in rule.text() and "two-qubit" in rule.text()


def test_optuna_trials_are_typed_with_their_intermediate_values(tmp_path: Path) -> None:
    from qcclass.demo.secciones import optuna_trials

    path = tmp_path / "historial.csv"
    path.write_text(
        "intento,estado,equipo,param_dim,f1_algoritmo,f1_familia,f1_bloques,paso_recorte,"
        "inicio,fin,horas,motivo,repite_intento,reencolado_de,mejor_hasta_ahora\n"
        '0,COMPLETE,rtx3050,64,0.975,0.98,"[0.97, 0.98, 0.975, 0.97, 0.98]",,'
        "2026-11-25T23:00:00,2026-11-26T01:00:00,2.0,,,,0.975\n"
        '1,PRUNED,m1pro,128,,,"[0.9]",1000,2026-11-26T00:00:00,2026-11-26T00:30:00,0.5,,,,0.975\n'
        "2,FAIL,rtx3050,64,,,,,2026-11-26T01:00:00,2026-11-26T01:00:00,0.0,techo_tiempo,,0,0.975\n",
        encoding="utf-8",
    )
    from zoneinfo import ZoneInfo

    madrid = ZoneInfo("Europe/Madrid")
    trials = optuna_trials(path, {1: {1000: 0.9, 50: 0.88}}, madrid)
    assert [t.state for t in trials] == ["complete", "pruned", "failed"]
    assert trials[0].value == 97.5 and trials[0].best_so_far == 97.5  # % like the phases
    assert trials[0].block_values == [97.0, 98.0, 97.5, 97.0, 98.0]
    assert trials[1].block_values == [90.0, None, None, None, None]
    assert [(v.step, v.value) for v in trials[1].intermediate] == [(50, 88.0), (1000, 90.0)]
    assert trials[0].started_at == "2026-11-25T23:00:00+01:00"  # the storage clock (CET)
    assert trials[2].fail_reason == "techo_tiempo" and trials[2].requeued_from == 0
    assert trials[0].params == {"dim": 64} and trials[0].fail_reason is None
    path.write_text(path.read_text().replace("techo_tiempo", "otro"), encoding="utf-8")
    with pytest.raises(ValueError, match="failure reason"):
        optuna_trials(path, {}, madrid)


def test_limit_note_explains_more_trials_than_the_limit() -> None:
    from qcclass.demo.exportar import limit_note

    def trial(number, state, reason=None, duplicate=None):
        return s.OptunaTrial(
            number=number,
            state=state,
            fail_reason=reason,
            machine="rtx3050",
            started_at=None,
            finished_at=None,
            hours=None,
            params={},
            value=None,
            value_family=None,
            block_values=[None] * 5,
            intermediate=[],
            duplicate_of=duplicate,
            requeued_from=None,
            best_so_far=None,
        )

    trials = [
        trial(0, "failed", "error"),
        trial(1, "complete"),
        trial(2, "complete", duplicate=1),
        trial(3, "pruned"),
        trial(4, "failed", "techo_tiempo"),
    ]
    note = limit_note(trials, 3)
    assert "2 complete, 1 of them repeating" in note and "1 pruned = 3" in note
    assert "(2: 1 error, 1 techo_tiempo" in note and "has 5 trials" in note


def test_search_dates_carry_their_offset_and_int_ranges_are_integers(repo_root: Path) -> None:
    from qcclass.demo.secciones import search_settings, search_space
    from qcclass.entrenamiento.busqueda_gnn import load_search_config

    search = load_search_config(repo_root / "configs/experimentos/gnn_busqueda.yaml")
    space = {p.name: p for p in search_space(search)}
    assert space["capas"].low == 3 and isinstance(space["capas"].low, int)
    assert json.loads(space["capas"].model_dump_json())["high"] == 6  # not 6.0
    first = s.OptunaTrial(
        number=0,
        state="complete",
        fail_reason=None,
        machine="rtx3050",
        started_at="2026-11-25T23:21:16+01:00",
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
    settings = search_settings(search, [first], [])
    assert settings.started_at == "2026-11-25T23:21:16+01:00"
    assert settings.deadline == "2026-11-28T23:21:16+01:00"
    validator = jsonschema.Draft202012Validator({"type": "string", "pattern": s.DATETIME_PATTERN})
    assert not validator.is_valid("2026-11-25T23:21:16")  # an instant needs its offset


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


# --------------------------------------------------------------------------------------------
# Provenance and privacy (phase 18 review)
# --------------------------------------------------------------------------------------------


def _provenance_export(tmp_path: Path, provisional: bool, sections: str, circuit: str) -> Path:
    from qcclass.demo.exportar import CIRCUIT_FILE, CIRCUITS_DIR, GLOBAL_FILE, TEST_SECTIONS

    out = tmp_path / ("provisional" if provisional else "final")
    (out / CIRCUITS_DIR / "uno").mkdir(parents=True)
    data = {"provisional": provisional, **{k: {"provenance": sections} for k in TEST_SECTIONS}}
    (out / GLOBAL_FILE).write_text(json.dumps(data), encoding="utf-8")
    (out / CIRCUITS_DIR / "uno" / CIRCUIT_FILE).write_text(
        json.dumps({"provenance": circuit}), encoding="utf-8"
    )
    return out


def test_blocks_from_test_never_carry_validation_in_the_final_export(tmp_path: Path) -> None:
    from qcclass.demo.exportar import check_provenance

    check_provenance(_provenance_export(tmp_path / "a", False, "final", "posterior"))
    check_provenance(_provenance_export(tmp_path / "b", True, "validation", "validation"))
    for provisional, sections, circuit, message in (
        (False, "final", "validation", "circuit uno"),  # a gallery circuit of test
        (False, "validation", "posterior", "global.reference_map"),  # UMAP of test
        (False, None, "posterior", "global.reference_map"),
        (True, "validation", "posterior", "provisional export"),
    ):
        out = _provenance_export(
            tmp_path / f"{provisional}{sections}{circuit}", provisional, sections, circuit
        )
        with pytest.raises(ValueError, match=message):
            check_provenance(out)


def test_phase_metrics_take_the_provenance_of_their_report(tmp_path: Path, repo_root: Path) -> None:
    from qcclass.demo.fases import load_phases, provenance_of

    assert provenance_of("results/final/RESUMEN.md") == "final"
    assert provenance_of("results/posterior/A/RESUMEN.md") == "posterior"
    assert provenance_of("results/busqueda_gnn/gnn_aleatorio_v1/RESUMEN.md") == "validation"

    def official_as_validation(phases):
        for phase in phases:
            for metric in phase.get("metricas") or []:
                if metric["archivo"].startswith("results/final/"):
                    metric["procedencia"] = "validation"

    with pytest.raises(ValueError, match="gives final"):
        load_phases(_phases_yaml(tmp_path, repo_root, official_as_validation), repo_root)


def test_private_ips_and_home_paths_are_rewritten() -> None:
    from qcclass.demo.privacidad import clean, clean_text, findings

    text = (
        "clientes con `grpc://192.168.1.133:13000`; IP 192.168.1.133 → 192.168.1.142; "
        "10.0.0.7 y 172.20.1.2:80; .env: /home/samue/QTagger/.env y "
        "/Users/alguien/Developer/personal/QTagger/results/final/RESUMEN.md; "
        "/home/samue/.wslconfig; versión 3.18.0.1 y 172.32.0.1 no son privadas"
    )
    cleaned = clean_text(text, "QTagger")
    assert "grpc://IP local`" in cleaned and "IP IP local → IP local" in cleaned
    assert "IP local y IP local;" in cleaned
    assert ".env: .env y results/final/RESUMEN.md;" in cleaned
    assert "~/.wslconfig" in cleaned
    assert "3.18.0.1" in cleaned and "172.32.0.1" in cleaned
    assert not list(findings(cleaned))
    data = {"a": [text], "source": text}
    kept = clean(data, "QTagger", frozenset({"source"}))
    assert kept["source"] == text and not list(findings(kept["a"]))  # code is not rewritten
    assert [m for _, m in findings(kept)][0].startswith("192.168")  # but it is reported


def test_exports_of_this_machine_carry_no_private_data(repo_root: Path) -> None:
    """The 10 JSON of the demo export and codigo.json, where they were generated here
    (``exports/`` is not versioned)."""
    from qcclass.demo.privacidad import findings

    files = sorted((repo_root / "exports" / "demo").rglob("*.json"))
    if not files:
        pytest.skip("no export here")
    for path in files:
        found = list(findings(json.loads(path.read_text(encoding="utf-8"))))
        assert not found, f"{path.relative_to(repo_root)}: {found[:3]}"


def test_unmeasured_hours_are_null_with_their_note(repo_root: Path) -> None:
    from types import SimpleNamespace

    from qcclass.demo.fases import load_phases, phases_section

    discarded = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED", start_time=0, end_time=720, run_id="4eb372fa" * 4),
        data=SimpleNamespace(
            metrics={}, tags={"equipo": "m3pro", "descartado": "true", "motivo_descarte": "x"}
        ),
    )
    valid = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED", start_time=0, end_time=500, run_id="b" * 32),
        data=SimpleNamespace(metrics={}, tags={"equipo": "m3pro"}),
    )
    client = SimpleNamespace(
        get_experiment_by_name=lambda name: SimpleNamespace(experiment_id=name),
        search_runs=lambda ids, max_results: [discarded, valid] if ids == ["posterior"] else [],
    )
    entries = load_phases(repo_root / "docs" / "FASES.yaml", repo_root)
    row = {p.id: p for p in phases_section(entries, [], client).data}["17b"]
    assert row.compute_hours is None
    assert row.compute_hours_note == "not measured: analyses ran outside MLflow runs"
    assert [(h.machine, h.hours) for h in row.lost_hours] == [("m3pro", 0.0002)]


def test_ensemble_explanations_and_a_block_without_gates(tmp_path: Path, repo_root: Path) -> None:
    """Final export: importances are mean and deviation over the models of the ensemble; a
    block without F2 gates (``permutation`` of ae) has no occlusion and removes no gate."""
    first, second = _trained(tmp_path / "a"), _trained(tmp_path / "b")
    with torch.no_grad():
        for parameter in second.model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    demo = load_demo_config(repo_root / "configs/experimentos/demo_provisional.yaml", repo_root)
    demo = replace(demo, ig=_ig(16), output=tmp_path / "out")
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(60, 2 * first.config.dim))
    detector = Mahalanobis.fit(vectors, rng.integers(0, 3, 60), CLASSES, vectors, 0.95)
    context = Context(
        config=None,
        demo=demo,
        trained=first,
        model_info=model_info(first, demo),
        classes=CLASSES,
        families=FAMILIES,
        detector=detector,
        map_pca=None,
        blocks={},
        provisional=False,
        ensemble=[first, second],
        unknown_model=second,
        unknown_reference="the other network",
        map_position=lambda circuit_id, summary: [1.0, 2.0],
    )
    circuit = _blocky_circuit().remove_final_measurements(inplace=False)
    circuit.append(QuantumCircuit(1, name="vacio").to_gate(), [0])  # no F2 gate
    circuit.measure_all()
    choice = Choice("c", "unknown", "test", None, circuit, None, provenance="posterior")
    export = export_circuit(choice, context, tmp_path / "out" / "c")
    assert export.provenance == "posterior" and not export.provisional
    ig = export.explanation
    assert ig.num_models == 2 and ig.gates.std is not None
    assert all(b.std is not None for b in ig.blocks)
    empty = [b for b in export.explanation_occlusion.blocks if b.name == "vacio"]
    assert len(empty) == 1 and empty[0].mean is None and empty[0].removed_gates == []
    assert export.unknown.reference == "the other network"
    assert export.unknown.map_position == [1.0, 2.0]
    assert export.original.qasm.startswith("OPENQASM 3") and export.original.drawing
    assert (tmp_path / "out" / "c" / export.original.drawing).is_file()
