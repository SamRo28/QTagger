"""Tests of the phase 15: final-models configuration, a GNN run that never waits for MLflow,
saved weights and their provenance, the clean-tree rule, the probe estimate and the baseline
determinism check."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_gnn import synthetic  # noqa: F401 - fixture

from qcclass.entrenamiento import modelos_finales
from qcclass.entrenamiento.gnn import RESULT_FILE, TrainingSettings, run_identity
from qcclass.entrenamiento.gnn_experimento import GNNExperiment, RunSetup
from qcclass.entrenamiento.modelos_finales import (
    MODEL_FILE,
    MODEL_INFO,
    DirtyWorkingTreeError,
    gnn_directory,
    load_final_config,
    probe_estimate,
    require_clean_tree,
)
from qcclass.lineabase.finales import Finalist, NotDeterministicError, fit_rung
from qcclass.modelos.gnn import CircuitGNN, GNNConfig
from qcclass.seguimiento.procedencia import Provenance
from qcclass.seguimiento.registro import PENDING_FILE, pending_spools, send_pending

MODEL = {"tipo_capa": "gine", "dim": 16, "capas": 2, "dropout": 0.1}


def test_repository_configuration_follows_the_preregistration(repo_root: Path) -> None:
    final = load_final_config(repo_root / "configs/experimentos/modelos_finales.yaml", repo_root)
    assert final.gnn_seeds == tuple(range(100, 110)) == final.baseline_seeds
    assert final.gnn_protocols[0] == "abierto" and final.train_only == ("abierto",)
    assert set(final.gnn_protocols) == {
        "abierto",
        "aleatorio",
        "por_tamano",
        "por_nivel",
        "oraculos_no_vistos",
    }
    assert "abierto" not in final.baseline_protocols and len(final.baseline_protocols) == 4
    assert final.gnn_config.is_file() and final.baseline_config.is_file()
    assert final.baseline_studies == {
        "e7": "linea_base_v1.e7.random_forest.algoritmo",
        "f3": "linea_base_v1.f3.random_forest.algoritmo",
        "wl": "linea_base_v1.wl.hist_gradient_boosting.algoritmo.r2",
    }
    assert final.deterministic == ("wl",)
    assert final.mlflow_experiment != final.probe.mlflow_experiment


def _experiment() -> GNNExperiment:
    training = TrainingSettings(
        epocas=3,
        tasa_aprendizaje=1e-2,
        regularizacion_pesos=1e-4,
        presupuesto_nodos=120,
        precision_mixta=False,
        evaluar_cada=3,
    )
    return GNNExperiment(
        name="t",
        mlflow_experiment="t",
        seed=1,
        model=MODEL,
        training=training,
        amp_check_block=0,
        amp_tolerance=0.01,
        raw={"nombre": "t"},
    )


def _setup(experiment: GNNExperiment, seed: int) -> RunSetup:
    params = run_identity(
        experiment.model, experiment.training, seed, device="cpu", micro_nodes=None
    )
    tags = {
        "git_commit": "abc",
        "git_sucio": "False",
        "version_dataset": "v",
        "huella_dataset": "h",
    }
    return RunSetup(
        training=experiment.training,
        seed=seed,
        device="cpu",
        threads=None,
        provenance=Provenance(tags=tags, machine="prueba"),
        workers=0,
        micro=None,
        params=params,
    )


def test_final_gnn_run_without_mlflow(synthetic, fake_mlflow, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    """The server is down for the whole run: the training starts and ends anyway, saves the
    weights with their provenance and leaves the queue for enviar-pendientes; a relaunch
    skips the finished run."""
    pool, fold, graphs = synthetic
    log, state = fake_mlflow
    state["down"] = True
    experiment = _experiment()
    monkeypatch.setattr(
        modelos_finales, "run_setup", lambda config, exp, **kw: _setup(exp, kw["seed"])
    )
    config = SimpleNamespace(rutas=SimpleNamespace(graphs=graphs))

    def run(seed: int) -> dict:
        return modelos_finales._train_one(
            config,
            experiment,
            pool,
            fold,
            protocol="aleatorio",
            train_only=False,
            training=experiment.training,
            seed=seed,
            root=tmp_path / "finales",
            mlflow_experiment="finales",
            name="modelos_finales",
            device="cpu",
            workers=0,
            max_batches=None,
        )

    row = run(100)
    directory = gnn_directory(tmp_path / "finales", "aleatorio", 100)
    info = json.loads((directory / MODEL_INFO).read_text())
    assert info["semilla"] == 100 and info["git_commit"] == "abc" and info["version_dataset"] == "v"
    assert info["comprobacion"]["conjunto"] == "entrenamiento" and not row["reutilizado"]
    assert len(json.loads((directory / RESULT_FILE).read_text())["historial"]) == 3
    weights = torch.load(directory / MODEL_FILE, weights_only=True)["modelo"]
    model = CircuitGNN(GNNConfig.from_mapping(info["configuracion_modelo"], **info["dimensiones"]))
    model.load_state_dict(weights)  # strict: the saved sizes rebuild the same network
    assert info["pesos"]["sha256"] == modelos_finales.sha256(directory / MODEL_FILE)
    queued = json.loads((directory / "mlflow" / PENDING_FILE).read_text())
    assert queued[-1] == {"op": "end", "status": "FINISHED"} and log == []
    assert run(100)["reutilizado"]  # relaunch: nothing trained, nothing queued again
    assert json.loads((directory / "mlflow" / PENDING_FILE).read_text()) == queued
    info["huella"] = "otra"
    (directory / MODEL_INFO).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="never replaced silently"):
        run(100)
    state["down"] = False
    assert all(sent for _, sent in send_pending(tmp_path / "finales"))
    assert list(pending_spools(tmp_path / "finales")) == []
    assert ("end", "FINISHED") in log
    assert ("artifact", MODEL_FILE) in log and ("artifact", MODEL_INFO) in log


def test_clean_tree_is_required(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    with pytest.raises(DirtyWorkingTreeError, match="not a git repository"):
        require_clean_tree(tmp_path)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("commit", "-qm", "a")
    (tmp_path / "suelto.txt").write_text("untracked files do not count")
    assert require_clean_tree(tmp_path)["git_sucio"] == "False"
    (tmp_path / "a.txt").write_text("2")
    with pytest.raises(DirtyWorkingTreeError, match="uncommitted"):
        require_clean_tree(tmp_path)


def test_probe_estimate() -> None:
    experiment = GNNExperiment(
        name="t",
        mlflow_experiment="t",
        seed=1,
        model=MODEL,
        training=TrainingSettings(
            epocas=100, tasa_aprendizaje=1e-3, regularizacion_pesos=0, evaluar_cada=10
        ),
        amp_check_block=0,
        amp_tolerance=0.01,
        raw={},
    )
    history = [{"segundos_entrenamiento": 20.0, "segundos_evaluacion": 6.0}]
    rows = [
        {"protocolo": "abierto", "conjunto_comprobacion": "val", "historial": history},
        {"protocolo": "aleatorio", "conjunto_comprobacion": "entrenamiento", "historial": history},
        {"protocolo": "por_nivel", "conjunto_comprobacion": "entrenamiento", "historial": None},
    ]
    table = probe_estimate(rows, experiment, seeds=10).set_index("protocolo")
    assert list(table.index) == ["abierto", "aleatorio"]  # a reused probe run has no history
    assert (
        table.loc["abierto", "evaluaciones"] == 10 and table.loc["aleatorio", "evaluaciones"] == 1
    )
    assert table.loc["abierto", "horas"] == pytest.approx(10 * (2000 + 60) / 3600, abs=0.01)
    assert table.loc["aleatorio", "horas"] == pytest.approx(10 * (2000 + 6) / 3600, abs=0.01)


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), 30)
    x = rng.normal(size=(90, 5)) + y[:, None]
    return x, y


def test_deterministic_rung_keeps_one_model() -> None:
    x, y = _data()
    finalist = Finalist("wl", "s", "hist_gradient_boosting", {"max_iter": 20, "max_leaf_nodes": 8})
    kept, scores, columns = fit_rung(
        finalist,
        x,
        y,
        np.arange(90),
        None,
        seeds=(100, 101, 102),
        deterministic=True,
        n_classes=3,
    )
    assert [seed for seed, _ in kept] == [100] and set(scores) == {100, 101, 102}
    assert len(set(scores.values())) == 1 and columns is None


def test_random_rung_keeps_every_seed_and_refuses_to_be_called_deterministic() -> None:
    x, y = _data()
    finalist = Finalist("e7", "s", "random_forest", {"n_estimators": 5, "max_features": 0.5})
    kept, _, _ = fit_rung(
        finalist, x, y, np.arange(90), None, seeds=(100, 101), deterministic=False, n_classes=3
    )
    assert [seed for seed, _ in kept] == [100, 101]
    with pytest.raises(NotDeterministicError, match="stop and ask"):
        fit_rung(
            finalist, x, y, np.arange(90), None, seeds=(100, 101), deterministic=True, n_classes=3
        )
