"""Phase 13: F5 input, ablation configuration, reading rule, work order and report tables."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from qcclass.config import BootstrapConfig, ConfigError, EvaluationConfig
from qcclass.data.particiones import CV_PROTOCOL
from qcclass.entrenamiento.ablaciones import (
    COMPLETE,
    DOUBTFUL,
    EFFECT,
    NOISE,
    STATE_FILE,
    cv_jobs,
    delta_sd,
    estimate_hours,
    fixed_jobs,
    load_ablation_config,
    pooled_sd,
    probe_jobs,
    read_ablation,
    reading,
    run_ablations,
)
from qcclass.entrenamiento.bloques import CrossValidationPool, FoldTraining
from qcclass.entrenamiento.gnn import TrainingSettings, train_block
from qcclass.entrenamiento.informe_ablaciones import (
    cv_table,
    fixed_table,
    runs_table,
    sensitivity_table,
    summary_markdown,
    winner_table,
)
from qcclass.evaluacion.predicciones import make_table
from qcclass.formatos.comun import LabelVocabulary
from qcclass.formatos.construir import DAG_DIR, QUBIT_DIR
from qcclass.formatos.grafo_dag import INDEX_FILE, save_graph
from qcclass.modelos.aristas import QubitTransform, graph_input

CONFIG = Path("configs/experimentos/gnn_ablaciones.yaml")
FAST = EvaluationConfig(semilla=1, bootstrap=BootstrapConfig(remuestreos=200, nivel=0.95), top_k=3)


@pytest.fixture
def config(repo_root: Path, monkeypatch):
    monkeypatch.chdir(repo_root)
    return load_ablation_config(CONFIG)


# --------------------------------------------------------------------------------------------
# Rule
# --------------------------------------------------------------------------------------------


def test_rule_formulas_and_thresholds() -> None:
    sigma = 0.004
    assert delta_sd(sigma, 1, 3, 5) == pytest.approx(sigma * math.sqrt((1 + 1 / 3) / 5))
    assert delta_sd(sigma, 3, 3, 5) == pytest.approx(sigma * math.sqrt((1 / 3 + 1 / 3) / 5))
    assert delta_sd(sigma, 5, 5, 1) == pytest.approx(sigma * math.sqrt(2 / 5))
    assert reading(0.0199, 0.01, 2, 3) == NOISE
    assert reading(-0.02, 0.01, 2, 3) == DOUBTFUL  # the lower bound is doubtful
    assert reading(0.0299, 0.01, 2, 3) == DOUBTFUL
    assert reading(-0.03, 0.01, 2, 3) == EFFECT
    groups = [[0.97, 0.975, 0.972], [0.96, 0.965, 0.961]]
    sd, freedom = pooled_sd(groups)
    assert freedom == 4
    assert sd == pytest.approx(math.sqrt(np.mean([np.var(g, ddof=1) for g in groups])))


def test_read_ablation_uses_the_mean_of_the_complete_seeds() -> None:
    complete = {b: [0.97 + 0.001 * b, 0.972 + 0.001 * b, 0.968 + 0.001 * b] for b in range(5)}
    ablation = {b: [0.96 + 0.001 * b] for b in range(5)}
    result = read_ablation(ablation, complete, 0.003, 2, 3)
    assert result["delta"] == pytest.approx(-0.01)
    assert result["sd_delta"] == pytest.approx(0.003 * math.sqrt((1 + 1 / 3) / 5))
    assert result["lectura"] == EFFECT and result["semillas"] == 1
    with pytest.raises(ValueError, match="blocks differ"):
        read_ablation({0: [0.9]}, complete, 0.003, 2, 3)


# --------------------------------------------------------------------------------------------
# Configuration and work order
# --------------------------------------------------------------------------------------------


def test_ablation_configuration(config, tmp_path: Path) -> None:
    assert list(config.models) == [
        COMPLETE,
        "sin_angulos",
        "solo_adelante",
        "sin_direccion",
        "sin_rol",
        "grafo_cubits",
        "sin_familia",
        "sin_jk",
    ]
    assert config.complete_seeds == (43, 44) and config.ablation_seeds == (42,)
    assert config.doubtful_seeds == (43, 44) and config.fixed_seeds == (42, 43, 44, 45, 46)
    assert not config.models["sin_familia"].family_interpretable
    assert config.models["grafo_cubits"].training.grafo == "cubits"
    assert config.models["sin_jk"].model["jumping_knowledge"] is False
    assert config.base.seed == config.reference["semilla"] == 42
    experiment = config.experiment("sin_rol")
    assert experiment.name == "gnn_ablaciones_sin_rol"
    assert experiment.training.variante_aristas == "sin_rol"
    assert config.experiment(COMPLETE, test=True).mlflow_experiment == "gnn_ablaciones_prueba"
    jobs = cv_jobs(config, 5)
    assert len(jobs) == 10 + 7 * 5 and jobs[0].variant == COMPLETE
    assert all(j.seed == 42 for j in jobs if j.variant != COMPLETE)
    assert len(fixed_jobs(config)) == 8 * 5
    assert len(probe_jobs(config)) == 16
    broken = tmp_path / "roto.yaml"
    broken.write_text(CONFIG.read_text().replace("completo_cv: [43, 44]", "completo_cv: [42]"))
    with pytest.raises(ConfigError, match="reference"):
        load_ablation_config(broken)


def test_doubtful_ablations_get_the_extra_seeds(config, tmp_path: Path) -> None:
    # sin_rol lands between 2 and 3 SD, sin_jk far away, the rest at the complete's level
    complete = {42: 0.970, 43: 0.972, 44: 0.968}
    sigma = pooled_sd([list(complete.values())] * 5)[0]
    doubtful_delta = 2.5 * delta_sd(sigma, 1, 3, 5)
    calls = []

    def train(*, experiment, block, protocol, seed, training, tags):
        calls.append((tags["variante"], protocol, block, seed))
        name = tags["variante"]
        value = complete.get(seed, 0.97) if name == COMPLETE else 0.97
        if name == "sin_rol" and protocol == CV_PROTOCOL:
            value = 0.97 - (doubtful_delta if seed == 42 else 0.0)
        if name == "sin_jk":
            value = 0.90
        return SimpleNamespace(f1_macro_algoritmo=value)

    state = run_ablations(config, train, {b: complete[42] for b in range(5)}, tmp_path, blocks=5)
    extra = [c for c in calls if c[0] == "sin_rol" and c[3] in (43, 44) and c[1] == CV_PROTOCOL]
    assert len(extra) == 10
    assert not any(c[0] == "sin_jk" and c[3] != 42 and c[1] == CV_PROTOCOL for c in calls)
    assert state["etapa"] == "dudosas" and state["ablaciones"]["sin_rol"]["semillas"] == 3
    assert state["ablaciones"]["sin_jk"]["lectura"] == EFFECT
    assert state["ablaciones"]["sin_angulos"]["lectura"] == NOISE
    assert sum(1 for c in calls if c[1] == "por_tamano") == 40
    assert calls.index(extra[0]) < min(i for i, c in enumerate(calls) if c[1] == "por_tamano")
    saved = json.loads((tmp_path / STATE_FILE).read_text())
    assert saved["sigma"] == pytest.approx(sigma)


def test_estimate_counts_every_run(config) -> None:
    times = pd.DataFrame(
        [
            {
                "variante": name,
                "protocolo": protocol,
                "segundos_entrenamiento_epoca": 12.0,
                "segundos_evaluacion": 6.0,
            }
            for name in config.models
            for protocol in (CV_PROTOCOL, "por_tamano")
        ]
    )
    table = estimate_hours(config, times, 5, doubtful=1)
    minutes = (100 * 12 + 10 * 6) / 60
    assert table["minutos_por_ejecucion"].iloc[0] == pytest.approx(minutes)
    assert table["ejecuciones"].sum() == 45 + 40
    assert table["horas"].sum() == pytest.approx(85 * minutes / 60)
    assert table.attrs["horas_por_dudosa"] == pytest.approx(10 * minutes / 60)


# --------------------------------------------------------------------------------------------
# F5 input
# --------------------------------------------------------------------------------------------


def _qubit_graph(rng: np.random.Generator, qubits: int, label: int) -> Data:
    pairs = [(q, q + 1) for q in range(qubits - 1)]
    sources = [a for a, b in pairs] + [b for a, b in pairs]
    targets = [b for a, b in pairs] + [a for a, b in pairs]
    weights = rng.integers(1, 50, len(pairs)).tolist() * 2
    x = np.column_stack([rng.integers(0, 200, qubits) + 40 * label, rng.integers(0, 3, qubits)])
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor([sources, targets], dtype=torch.long).reshape(2, -1),
        edge_weight=torch.tensor(weights, dtype=torch.float32),
        num_nodes=qubits,
    )


def test_qubit_graph_input_and_training(tmp_path: Path, monkeypatch) -> None:
    graph = _qubit_graph(np.random.default_rng(0), 4, 1)
    out = QubitTransform()(graph)
    assert out.x.shape == (4, 2) and out.edge_attr.shape == (6, 1)
    assert torch.allclose(out.edge_attr[:, 0], torch.log1p(graph.edge_weight))
    assert "edge_weight" not in out
    inputs = graph_input("cubits", "completo")
    assert (inputs.directory, inputs.node_dim, inputs.edge_dim) == (QUBIT_DIR, 2, 1)
    with pytest.raises(ValueError, match="F4 ablations"):
        graph_input("cubits", "sin_rol")
    with pytest.raises(ValueError, match="F4 ablations"):
        TrainingSettings(
            epocas=1,
            tasa_aprendizaje=1e-3,
            regularizacion_pesos=0,
            grafo="cubits",
            variante_aristas="solo_adelante",
        )

    rng = np.random.default_rng(3)
    graphs = tmp_path / "graphs"
    rows = []
    for g in range(20):
        circuit = f"c{g}"
        save_graph(
            _qubit_graph(rng, int(rng.integers(2, 9)), g % 2), graphs / QUBIT_DIR / f"{circuit}.pt"
        )
        rows.append(
            {
                "id": circuit,
                "group_id": circuit,
                "bloque": g % 5,
                "clase": "ab"[g % 2],
                "familia": "f",
                "y_algoritmo": g % 2,
                "y_familia": 0,
                "solo_evaluacion": False,
            }
        )
    pd.DataFrame({"id": [r["id"] for r in rows]}).to_csv(
        graphs / QUBIT_DIR / INDEX_FILE, index=False
    )
    (graphs / DAG_DIR).mkdir(parents=True)
    dag_sizes = {r["id"]: 10 + i for i, r in enumerate(rows)}  # F4 counts: batches of ~3
    pd.DataFrame({"id": list(dag_sizes), "n_nodos": list(dag_sizes.values())}).to_csv(
        graphs / DAG_DIR / INDEX_FILE, index=False
    )
    import qcclass.entrenamiento.gnn as training_module

    seen = []
    original = training_module.NodeBudgetBatchSampler

    def recording(sizes, *args, **kwargs):
        seen.append(list(sizes))
        return original(sizes, *args, **kwargs)

    monkeypatch.setattr(training_module, "NodeBudgetBatchSampler", recording)
    pool = CrossValidationPool(pd.DataFrame(rows), LabelVocabulary(("a", "b"), ("f",), (), ()), 5)
    blocks = pool.rows["bloque"].to_numpy()
    fold = FoldTraining(0, np.flatnonzero(blocks != 0), np.flatnonzero(blocks == 0), {})
    result = train_block(
        pool=pool,
        fold=fold,
        graphs_dir=graphs,
        model_settings={"dim": 8, "capas": 2},
        training=TrainingSettings(
            epocas=2,
            tasa_aprendizaje=1e-2,
            regularizacion_pesos=0,
            grafo="cubits",
            precision_mixta=False,
            presupuesto_nodos=30,
        ),
        seed=1,
        device="cpu",
        directory=tmp_path / "run",
    )
    assert 0 <= result.f1_macro_algoritmo <= 1
    train_ids = pool.rows["id"].to_numpy()[fold.train_index]
    assert seen[0] == [dag_sizes[i] for i in train_ids]  # batches follow the F4 counts
    assert "n_nodos" not in pd.read_csv(graphs / QUBIT_DIR / INDEX_FILE).columns
    assert result.extra["identidad"]["entrenamiento"]["grafo"] == "cubits"


# --------------------------------------------------------------------------------------------
# Report tables
# --------------------------------------------------------------------------------------------


def _table(rng: np.random.Generator, ids: list[str], accuracy: float, block: int) -> pd.DataFrame:
    y = np.arange(len(ids)) % 3
    predicted = np.where(rng.random(len(ids)) < accuracy, y, rng.integers(0, 3, len(ids)))
    return make_table(
        ids,
        [f"g{i // 2}" for i in range(len(ids))],
        {"algoritmo": y, "familia": y % 2},
        {"algoritmo": np.eye(3)[predicted], "familia": np.eye(2)[predicted % 2]},
        block=block,
    )


def test_report_tables(config) -> None:
    rng = np.random.default_rng(5)
    runs = []
    accuracy = {COMPLETE: 0.9, "sin_jk": 0.6}
    for name in (COMPLETE, "sin_jk", "sin_familia"):
        seeds = (42, 43, 44) if name == COMPLETE else (42,)
        for seed in seeds:
            for block in range(5):
                ids = [f"b{block}_{i}" for i in range(60)]
                runs.append(
                    {
                        "variante": name,
                        "protocolo": CV_PROTOCOL,
                        "bloque": block,
                        "semilla": seed,
                        "run_id": f"{name}{seed}{block}",
                        "predicciones": _table(rng, ids, accuracy.get(name, 0.9), block),
                    }
                )
    for name in config.models:
        for seed in config.fixed_seeds:
            runs.append(
                {
                    "variante": name,
                    "protocolo": "por_tamano",
                    "bloque": 0,
                    "semilla": seed,
                    "run_id": f"pt{name}{seed}",
                    "predicciones": _table(
                        rng, [f"v{i}" for i in range(80)], 0.95 if name == "sin_rol" else 0.85, 0
                    ),
                }
            )
    n = {"algoritmo": 3, "familia": 2}
    table = runs_table(runs, n)
    cv, state = cv_table(config, table, runs, n, FAST, 5)
    rows = cv.set_index("variante")
    assert state["grados_libertad"] == 10
    assert rows.loc["sin_jk", "lectura"] == EFFECT and rows.loc["sin_jk", "delta_algoritmo"] < 0
    assert rows.loc["sin_jk", "bootstrap_algoritmo_ic_sup"] < 0
    assert np.isnan(rows.loc["sin_familia", "delta_familia"])
    assert "bootstrap_familia_diferencia" in rows.columns
    assert np.isnan(rows.loc["sin_familia", "bootstrap_familia_diferencia"])
    assert rows.loc["sin_rol", "lectura"] == "pendiente"
    fixed, fixed_state = fixed_table(config, table, runs, n, FAST)
    assert fixed_state["grados_libertad"] == 8 * 4
    fixed = fixed.set_index("variante")
    assert fixed.loc["sin_rol", "delta_algoritmo"] > 0
    assert np.isnan(fixed.loc["sin_familia", "f1_familia"])
    assert fixed["dispersion_alta"].dtype == bool

    # sensitivity: the complete model without its seed 42 (the reference trial)
    sensitivity, sensitivity_state = sensitivity_table(config, table, runs, n, FAST, 5)
    assert sensitivity_state["semillas_completo"] == 2
    assert sensitivity_state["grados_libertad"] == 5
    assert sensitivity_state["sin_semilla_completo"] == 42
    rows = sensitivity.set_index("variante")
    assert rows.loc["sin_jk", "lectura"] == EFFECT
    for seed in (43, 44):
        assert rows.loc["sin_jk", f"bootstrap_s{seed}_ic_sup"] < 0
    assert rows.loc["sin_rol", "lectura"] == "pendiente"
    complete = table[(table["variante"] == COMPLETE) & (table["protocolo"] == CV_PROTOCOL)]
    expected = (
        complete.loc[complete["semilla"] == 42, "f1_algoritmo"].to_numpy()
        - complete[complete["semilla"] != 42].groupby("bloque")["f1_algoritmo"].mean().to_numpy()
    )
    winner = winner_table(config, table)
    assert list(winner["bloque"]) == list(range(5))
    assert np.allclose(winner["diferencia"], expected)

    summary = summary_markdown(
        config,
        {
            "validacion_cruzada": cv,
            "por_tamano": fixed.reset_index(),
            "sensibilidad": sensitivity,
            "ganador": winner,
            "estado_cv": state,
            "estado_fijo": fixed_state,
            "estado_sensibilidad": sensitivity_state,
        },
    )
    assert "## Sensibilidad" in summary and "nan" not in summary
