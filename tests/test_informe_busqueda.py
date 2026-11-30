"""Report of the GNN search (phase 12): history, plateau, importances, baseline comparison."""

import datetime as dt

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
