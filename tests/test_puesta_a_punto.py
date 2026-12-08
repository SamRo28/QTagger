"""Phase 16 (``qcclass.puesta_a_punto``): configuration, the train/val-only guard, metrics,
signatures, motifs, attributions and the unknown threshold."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from qcclass.formatos.comun import GateRecord
from qcclass.formatos.grafo_dag import dag_graph
from qcclass.modelos.aristas import EdgeTransform
from qcclass.modelos.gnn import CircuitGNN, GNNConfig
from qcclass.puesta_a_punto import atribucion, datos, desconocidos, firmas, metricas, motivos
from qcclass.puesta_a_punto.configuracion import IGSettings, load_tuning_config
from qcclass.puesta_a_punto.modelos import FinalGNN


def test_configuration_follows_the_preregistration(repo_root: Path) -> None:
    tuning = load_tuning_config(repo_root / "configs/experimentos/puesta_a_punto.yaml")
    assert tuning.protocol == "abierto" and tuning.seeds == tuple(range(100, 110))
    assert (tuning.ig.steps, tuning.ig.retry_steps) == (256, 1024)
    assert tuning.ig.relative_error == tuning.ig.absolute_error == tuning.ig.max_excluded == 0.05
    assert tuning.explainer.seeds == (100, 101, 102) and tuning.explainer.epochs == 200
    assert tuning.explainer.learning_rate == 0.01
    assert tuning.blocks["grover"] == ("difusor",) and tuning.blocks["ae"] == ("c-unitary",)
    assert tuning.blocks["cdkm_ripple_carry_adder"] == ("MAJ", "UMA")
    assert len(tuning.blocks) == 7
    assert (tuning.important_fraction, tuning.important_minimum) == (0.10, 3)
    assert (tuning.wl_iterations, tuning.angle_bins, tuning.motifs_per_class) == (2, 16, 3)
    assert len(tuning.expected("principal")) == 14 and len(tuning.expected("secundario")) == 18
    assert tuning.acceptance == 0.95


def test_only_train_and_val_are_ever_requested(monkeypatch) -> None:
    asked = []

    def fake_split_ids(config, protocol, sets, *, experiment):  # noqa: ANN001, ANN202
        asked.append(tuple(sets))
        return pd.DataFrame(
            {"id": ["a", "b"], "conjunto": ["train", "test"], "solo_evaluacion": [False, False]}
        )

    monkeypatch.setattr(datos, "split_ids", fake_split_ids)
    with pytest.raises(datos.ForbiddenSetError, match="test"):
        datos.load_sets(None, None, "abierto", "x")
    assert asked == [("train", "val")]


def test_auroc_and_precision_with_ties() -> None:
    block = np.array([True, True, False, False, False])
    assert metricas.auroc(np.array([5, 4, 3, 2, 1]), block) == 1.0
    assert metricas.auroc(np.ones(5), block) == 0.5
    assert metricas.auroc(np.array([1, 2, 3, 4, 5]), block) == 0.0
    assert math.isnan(metricas.auroc(np.ones(3), np.ones(3, dtype=bool)))
    assert metricas.precision_at_k(np.array([5, 4, 3, 2, 1]), block) == 1.0
    assert metricas.precision_at_k(np.ones(5), block) == pytest.approx(2 / 5)  # random order
    # one sure hit, then three tied for the last place (one in the block)
    assert metricas.precision_at_k(np.array([9, 1, 1, 1, 0]), block) == pytest.approx(
        (1 + 1 / 3) / 2
    )


def test_references() -> None:
    names = ["rz", "cx", "cx", "sx"]
    block = np.array([False, True, True, False])
    refs = metricas.references(names, block, np.array([False, True, True, True]))
    assert refs["aleatoria"] == (0.5, 0.5)
    assert refs["todas_cnot"] == (1.0, 1.0)
    assert refs["instrucciones_multicubit"][0] == pytest.approx(0.75)


def test_aggregate_is_a_macro_mean_with_a_group_interval() -> None:
    table = pd.DataFrame(
        {
            "clase": ["a"] * 6 + ["b"] * 2,
            "group_id": ["g1", "g1", "g2", "g3", "g4", "g5", "g6", "g6"],
            "v": [1.0, 1.0, 0.8, 0.9, 0.7, 1.0, 0.0, 0.2],
        }
    )
    result = metricas.aggregate(table, "v", resamples=2000, level=0.95, seed=1)
    assert result["por_clase"]["b"] == pytest.approx(0.1)
    assert result["macro"] == pytest.approx((np.mean([1, 1, 0.8, 0.9, 0.7, 1.0]) + 0.1) / 2)
    low, high = result["intervalo"]
    assert low <= result["macro"] <= high and result["circuitos_por_clase"] == {"a": 6, "b": 2}


def _g(name: str, *qubits: int, angle: float | None = None) -> GateRecord:
    return GateRecord(name, qubits, angle)


def test_uniform_superposition_needs_every_active_qubit() -> None:
    gates = [_g("rz", 0, angle=1.0), _g("sx", 1), _g("cx", 0, 1), _g("rz", 1, angle=1.0)]
    labels = ["h", "h", "cx", "h"]
    assert firmas.uniform_superposition(gates, labels).tolist() == [True, True, False, False]
    assert not firmas.uniform_superposition(gates, ["h", "x", "cx", "h"]).any()


def test_creating_entanglement_marks_the_h_and_the_controlled_gate() -> None:
    gates = [_g("sx", 0), _g("cx", 0, 1), _g("sx", 1), _g("cx", 0, 1)]
    labels = ["h", "cx", "h", "cx"]
    blocks = [0, 1, 2, 3]
    marked = firmas.creating_entanglement(gates, labels, blocks)
    assert marked.tolist() == [True, True, False, False]  # qubit 1 is the target of gate 3
    # a cz is h·cx·h on its target: whole instruction marked
    gates = [_g("sx", 0), _g("sx", 1), _g("cx", 0, 1), _g("sx", 1)]
    marked = firmas.creating_entanglement(gates, ["h", "cz", "cz", "cz"], [0, 1, 1, 1])
    assert marked.all()


def test_inverse_subcircuits_follow_shen_algorithm_2() -> None:
    h0, h1 = ("h", (0,), ()), ("h", (1,), ())
    ry, ry_inv = ("ry", (0,), (0.5,)), ("ry", (0,), (-0.5,))
    cx = ("cx", (0, 1), ())
    keys = [ry, cx, h1, cx, ry_inv]
    inverses = [ry_inv, cx, h1, cx, ry]
    found = firmas.inverse_subcircuits(keys, inverses)
    assert (0, 3, 2) in found  # [ry; cx] is followed by [cx; ry(-θ)]
    assert not firmas.inverse_subcircuits([ry, h0], [ry_inv, h0])
    unc = firmas.uncompute(keys, inverses, [0, 0, 1, 2, 3, 4])
    assert unc.tolist() == [True, True, True, False, True, True]  # h1 (layer 2) is not


def test_important_gates_and_motifs() -> None:
    importance = np.array([0.9, 0.8, -1.0, 0.0, 0.7, 0.6] + [0.0] * 24)
    important = motivos.important_gates(importance, 0.10, 3)
    assert np.flatnonzero(important).tolist() == [0, 1, 4]  # k = 3, positives only
    gates = [_g("sx", 0), _g("cx", 0, 1), _g("sx", 1), _g("rz", 0, angle=math.pi / 8 + 1e-3)]
    edges = dag_graph(gates, 2).edge_index.numpy()
    one = motivos.motifs_of(
        "c1", gates, edges, np.array([1, 1, 0, 0], bool), iterations=2, bins=16, min_gates=2
    )
    two = motivos.motifs_of(
        "c2", gates, edges, np.array([1, 1, 0, 0], bool), iterations=2, bins=16, min_gates=2
    )
    assert len(one) == 1 and one[0].hash == two[0].hash and one[0].nodes == (0, 1)
    assert motivos.node_label(gates[3], 16) == "rz:1"
    top = motivos.count_motifs(one + two + one, {"c1": "a", "c2": "a"}, 3)
    assert top == {"a": [(one[0].hash, 2)]}  # circuits, not occurrences
    assert "<svg" in motivos.motif_svg(gates, (0, 1), 16, "a #1")


def _tiny_model() -> FinalGNN:
    torch.manual_seed(0)
    config = GNNConfig.from_mapping(
        {"tipo_capa": "gine", "dim": 8, "capas": 2, "dropout": 0.0},
        node_dim=9,
        edge_dim=6,
        num_classes=3,
        num_families=2,
    )
    model = CircuitGNN(config).eval()
    info = {"configuracion_entrenamiento": {"presupuesto_nodos": 50}, "pesos": {"sha256": "x"}}
    return FinalGNN(100, model, EdgeTransform("completo"), info, "cpu")


def _circuit() -> list[GateRecord]:
    return [
        _g("rz", 0, angle=0.3),
        _g("sx", 0),
        _g("cx", 0, 1),
        _g("rz", 1, angle=1.2),
        _g("x", 2),
        _g("cx", 1, 2),
    ]


def test_integrated_gradients_are_complete_and_batched() -> None:
    gnn = _tiny_model()
    graph = gnn.transform(dag_graph(_circuit(), 3))
    result = atribucion.integrated_gradients(gnn, graph, target=1, steps=256)
    assert result.importance.shape == (6,)
    settings = IGSettings(256, 1024, 0.05, 0.05, 0.05)
    assert result.accepted(settings) and result.error < 0.05
    # the same with one copy per batch (node budget smaller than the graph)
    gnn.info["configuracion_entrenamiento"]["presupuesto_nodos"] = 1
    again = atribucion.integrated_gradients(gnn, graph, target=1, steps=256)
    assert np.allclose(again.importance, result.importance, atol=1e-5)


def test_ig_retries_with_more_steps() -> None:
    gnn = _tiny_model()
    graph = gnn.transform(dag_graph(_circuit(), 3))
    strict = IGSettings(2, 8, 0.0, 0.0, 0.05)  # nothing passes: both attempts run
    result, ok = atribucion.explain_ig(gnn, graph, 0, strict)
    assert not ok and result.steps == 8


def test_occlusion_and_gnnexplainer() -> None:
    gnn = _tiny_model()
    gates, labels = _circuit(), ["a", "a", "b", "b", "c", "c"]
    drops = atribucion.occlusion(gnn, gates, 3, labels, target=2)
    assert set(drops) == {"a", "b", "c"} and all(np.isfinite(list(drops.values())))
    assert math.isnan(atribucion.occlusion(gnn, gates, 3, ["a"] * 6, target=2)["a"])
    graph = gnn.transform(dag_graph(gates, 3))
    from qcclass.puesta_a_punto.configuracion import ExplainerSettings

    settings = ExplainerSettings((100,), 5, 0.01)
    mask = atribucion.gnnexplainer(gnn, graph, 2, settings, "c1")
    assert mask.shape == (6,) and ((mask >= 0) & (mask <= 1)).all()
    assert np.array_equal(mask, atribucion.gnnexplainer(gnn, graph, 2, settings, "c1"))


def test_unknown_threshold_accepts_the_share_of_known_val() -> None:
    rng = np.random.default_rng(0)
    classes = np.repeat([0, 1, 2], 100)
    train = rng.normal(size=(300, 4)) + classes[:, None] * 3
    val = rng.normal(size=(200, 4)) + np.repeat([0, 1], 100)[:, None] * 3
    logits = rng.normal(size=(200, 3))
    detector, scores = desconocidos.fit_detector(train, classes, val, logits, 0.95)
    accepted = desconocidos.accepted(detector, scores)
    for name, values in accepted.items():
        assert values.mean() == pytest.approx(0.95, abs=0.01), name
    far = detector.mahalanobis(np.full((1, 4), 50.0))
    assert far[0] > detector.thresholds["mahalanobis"]
