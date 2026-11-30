"""Report of the GNN search (phase 12): history, plateau, importances, baseline comparison."""

import datetime as dt
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
import pytest

from qcclass.config import BootstrapConfig, EvaluationConfig
from qcclass.entrenamiento.informe_busqueda import (
    compare_with_baseline,
    contingency,
    describe,
    importances,
    machine_table,
    parallel_table,
    plateau,
    repeat_runs,
    repeat_tables,
    search_time_estimates,
    trial_history,
    unique_complete,
)
from qcclass.evaluacion.predicciones import make_table

FAST = EvaluationConfig(semilla=1, bootstrap=BootstrapConfig(remuestreos=300, nivel=0.95), top_k=3)
DISTRIBUTIONS = {
    "dim": optuna.distributions.CategoricalDistribution([64, 128]),
    "tasa_aprendizaje": optuna.distributions.FloatDistribution(1e-4, 3e-3, log=True),
}
START = dt.datetime(2026, 11, 25, 23, 0)


def _trial(number: int, state: str, value: float | None, dim: int, rate: float, **attrs):
    blocks = attrs.pop("bloques", None)
    if blocks is not None:
        attrs["f1_bloques"] = blocks
        attrs["f1_familia_media"] = float(np.mean(blocks)) + 0.01
    return optuna.trial.create_trial(
        state=optuna.trial.TrialState[state],
        value=value,
        params={"dim": dim, "tasa_aprendizaje": rate},
        distributions=DISTRIBUTIONS,
        user_attrs={"equipo": "rtx3050", "huella": f"h{number}", **attrs},
        intermediate_values={10: 0.5} if state == "PRUNED" else {},
    )


def _study() -> optuna.Study:
    study = optuna.create_study(direction="maximize")
    rng = np.random.default_rng(0)
    for number in range(12):
        dim = 128 if number % 2 else 64
        rate = float(rng.uniform(1e-4, 3e-3))
        mean = (0.97 if dim == 128 else 0.90) + 0.001 * number
        blocks = list(mean + rng.normal(0, 0.005, 5))
        study.add_trial(
            _trial(number, "COMPLETE", float(np.mean(blocks)), dim, rate, bloques=blocks)
        )
    study.add_trial(_trial(12, "PRUNED", 0.5, 64, 1e-3))
    repeated = study.trials[11]
    study.add_trial(
        _trial(
            13,
            "COMPLETE",
            repeated.value,
            128,
            repeated.params["tasa_aprendizaje"],
            repite_intento=11,
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.FAIL,
            params={"dim": 128, "tasa_aprendizaje": 1e-3},
            distributions=DISTRIBUTIONS,
            user_attrs={"equipo": "m1pro", "motivo": "techo_tiempo"},
        )
    )
    return study


def test_history_plateau_and_importances() -> None:
    study = _study()
    history = trial_history(study)
    assert len(history) == 15 and list(history["intento"]) == list(range(15))
    assert history.loc[12, "paso_recorte"] == 10
    assert history.loc[14, "motivo"] == "techo_tiempo"
    assert history["mejor_hasta_ahora"].dropna().is_monotonic_increasing
    complete = unique_complete(study)
    assert [t.number for t in complete] == list(range(12))  # the repeat is left out
    flat = plateau(history)
    best = int(history.loc[history["f1_algoritmo"].idxmax(), "intento"])
    assert flat["mejor"] == best and flat["intentos"][0] == best
    assert all(history.loc[n, "f1_algoritmo"] >= flat["umbral"] for n in flat["intentos"])
    table = importances(complete, seed=3)
    assert set(table["hiperparametro"]) == {"dim", "tasa_aprendizaje"}
    assert table.loc[0, "hiperparametro"] == "dim"  # dim decides the value here
    assert table["algoritmo"].sum() == pytest.approx(1.0)
    assert len(parallel_table(complete)) == 12
    machines = machine_table(history).set_index("equipo")
    assert machines.loc["rtx3050", "completos"] == 12
    assert machines.loc["m1pro", "fallidos"] == 1


def test_search_time_estimates_take_the_median_per_configuration() -> None:
    times = pd.DataFrame(
        {
            "intento": [1, 2, 3],
            "equipo": ["rtx3050", "rtx3050", "m1pro"],
            "tipo_capa": ["gine"] * 3,
            "dim": [128] * 3,
            "capas": [5] * 3,
            "nodo_virtual": [False] * 3,
            "agregacion": ["media_max"] * 3,
            "segundos_entrenamiento_epoca": [13.0, 14.0, 70.0],
            "segundos_evaluacion": [2.0, 2.0, 7.0],
        }
    )
    files = search_time_estimates(times, "s")
    (entry,) = files["rtx3050"]["estimaciones"]
    assert entry["segundos_entrenamiento_epoca"] == pytest.approx(13.5)
    assert entry["intentos"] == [1, 2] and entry["modelo"]["capas"] == 5
    assert describe(
        {
            "tipo_capa": "gatv2",
            "dim": 64,
            "capas": 3,
            "nodo_virtual": True,
            "agregacion": "atencion",
            "epocas": 50,
        }
    ) == ("GATv2 64×3, nodo virtual, atención, 50 ép.")


def _predictions(accuracy: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 120
    y = np.arange(n) % 3
    y[::17] = -1  # family-only rows: only in the GNN table, never compared
    predicted = np.where(rng.random(n) < accuracy, np.maximum(y, 0), rng.integers(0, 3, n))
    return make_table(
        [f"c{i:03d}" for i in range(n)],
        [f"g{i // 2}" for i in range(n)],
        {"algoritmo": y},
        {"algoritmo": np.eye(3)[predicted]},
        block=0,
    )


def test_comparison_with_the_baseline_is_paired_and_exploratory() -> None:
    gnn = _predictions(0.95, 1)
    weak = _predictions(0.5, 2)
    weak = weak[weak["y_algoritmo"] >= 0]  # baseline tables only have algorithm rows
    metadata = pd.DataFrame(
        {
            "id": gnn["id"],
            "group_id": gnn["group_id"],
            "variante_comp": "",
            "n_qubits": "3",
            "nivel": np.where(np.arange(len(gnn)) % 2, "alg", "mapped"),
            "familia": "f",
            "algoritmo": "a",
            "construccion_mcx": "",
            "tipo_oraculo_dj": "",
        }
    )
    names = ("a", "b", "c")
    result = compare_with_baseline(gnn, {"debil": weak}, metadata, names, FAST, "s")
    entry = result["finalistas"]["debil"]
    assert result["exploratorio"] and result["n"] == len(weak)
    assert entry["global"]["diferencia"] > 0.2 and entry["global"]["ic_inf"] > 0
    assert set(entry["por_nivel"]) == {"alg", "mapped"}
    assert sum(v["n"] for v in entry["por_nivel"].values()) == len(weak)
    assert [c["clase"] for c in entry["por_clase"]] == list(names)
    report = {"algoritmo": {"por_clase": [{"clase": "a", "f1": 0.4, "soporte": 3}]}}
    check = contingency(report, result)
    assert check["activar_contingencia"] and check["clases_bajo_umbral"][0]["clase"] == "a"
    with pytest.raises(ValueError, match="same circuits"):
        compare_with_baseline(gnn, {"otro": weak.iloc[1:]}, metadata, names, FAST, "s")


class _FakeClient:
    """The few MLflow client calls of :func:`repeat_runs`."""

    def __init__(self, runs, tables, losses):
        self.runs, self.tables, self.losses = runs, tables, losses

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="1") if name == "repes" else None

    def search_runs(self, ids, order_by, max_results):
        return self.runs

    def get_metric_history(self, run_id, metric):
        return [SimpleNamespace(step=k, value=v) for k, v in self.losses[run_id].items()]

    def download_artifacts(self, run_id, path, directory):
        self.tables[run_id].to_parquet(f"{directory}/{path}")


def _run(run_id, params, start, status="FINISHED"):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, run_name=run_id, start_time=start, status=status),
        data=SimpleNamespace(params=params),
    )


def test_identical_runs_of_a_block_are_compared(tmp_path) -> None:
    def table(accuracy, seed, block):
        t = _predictions(accuracy, seed)
        t["y_familia"], t["pred_familia"] = t["y_algoritmo"].clip(lower=0) % 2, 0
        t["bloque"] = block
        return t

    oof = pd.concat([table(0.95, 1, 0), table(0.95, 9, 1).assign(id=lambda f: f["id"] + "x")])
    params = {"modelo.dim": "128", "semilla": "42", "bloque": "0"}
    search = _run("busq", {**params, "codigo": "viejo"}, 0)
    runs = [
        _run("r1", {**params, "codigo": "nuevo"}, 10),
        _run("r2", {**params, "codigo": "nuevo"}, 20),
        _run("r3", {**params, "codigo": "nuevo"}, 30, status="RUNNING"),  # left out
    ]
    tables = {"r1": table(0.95, 1, 0), "r2": table(0.9, 2, 0)}
    losses = {
        "busq": {1: 3.3, 10: 0.1, 30: 0.02, 100: 0.005},
        "r1": {1: 3.3, 10: 0.11, 30: 0.03, 100: 0.006},
        "r2": {1: 3.3, 10: 0.12},
    }
    client = _FakeClient(runs, tables, losses)
    entries = repeat_runs(client, search, oof, "repes", 0, tmp_path)
    assert [e["nombre"] for e in entries][1:] == ["repetición 1", "repetición 2"]
    executions, pairs = repeat_tables(entries, {"algoritmo": 3, "familia": 2})
    assert len(executions) == 3 and len(pairs) == 3
    assert executions.loc[0, "perdida_epoca10"] == 0.1 and np.isnan(
        executions.loc[2, "perdida_epoca100"]
    )
    same = pairs[(pairs["a"].str.startswith("búsqueda")) & (pairs["b"] == "repetición 1")]
    assert same["distintas_algoritmo"].item() == 0  # the same predictions
    assert pairs["porcentaje_distintas_algoritmo"].max() > 0
    assert executions.loc[0, "f1_algoritmo"] == executions.loc[1, "f1_algoritmo"]
    with pytest.raises(ValueError, match="does not repeat"):
        client.runs = [_run("r4", {**params, "semilla": "7"}, 40)]
        repeat_runs(client, search, oof, "repes", 0, tmp_path)
