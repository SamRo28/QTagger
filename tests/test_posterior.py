"""Phase 17b: the post-hoc analyses on synthetic data (no dataset, no test)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qcclass.final import comparaciones
from qcclass.posterior import clases_c1, comun, por_nivel


def _sample(n: int = 300, k: int = 5, seeds: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    groups = rng.integers(0, 60, size=n).astype(str)
    noisy = lambda p: np.where(rng.random((seeds, n)) < p, rng.integers(0, k, (seeds, n)), y)  # noqa: E731
    return y, groups, noisy(0.2), noisy(0.3)[:1]


def test_the_class_contributions_add_up_to_the_macro_f1() -> None:
    y, _, first, _ = _sample()
    cm = comun.confusions(y, first, 5)
    assert np.allclose(clases_c1.contribution(cm).sum(axis=-1), comparaciones.f1_macro(cm))


def test_the_contribution_intervals_split_the_d3_difference() -> None:
    y, groups, first, second = _sample()
    point, interval = clases_c1.contribution_intervals(
        y, groups, first, second, n_classes=5, resamples=400, seed=7, level=0.95
    )
    d3 = comparaciones.paired_d3(
        y,
        groups,
        comparaciones.SeededPredictions("a", first),
        comparaciones.SeededPredictions("b", second),
        n_classes=5,
        resamples=50,
        seed=7,
    )
    assert point.sum() == pytest.approx(d3["diferencia"], abs=1e-12)
    assert interval.shape == (5, 2)
    assert np.all(interval[:, 0] <= interval[:, 1])


def test_disagreements_use_the_seed_majority() -> None:
    rows = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "algoritmo": ["x", "x", "y"],
            "familia": ["f"] * 3,
            "nivel": ["alg"] * 3,
            "n_qubits": [3] * 3,
            "n_puertas": [9] * 3,
            "group_id": ["g1", "g2", "g3"],
            "y_algoritmo": [0, 0, 1],
        }
    )
    gnn = np.array([[1, 0, 1], [1, 0, 1], [0, 0, 1]])  # a: 1 of 3 right, b and c: 3 of 3
    rival = np.array([[0, 1, 1]])  # a right, b wrong, c right
    table = clases_c1.disagreements(rows, gnn, rival, ("x", "y"), majority=2)
    assert table.set_index("id")["acierta"].to_dict() == {"a": "WL", "b": "GNN"}
    assert table.set_index("id").loc["a", "prediccion_gnn"] == "y"


def test_saved_predictions_are_checked_and_aligned(tmp_path: Path) -> None:
    folder = tmp_path / "final" / "predicciones" / "aleatorio"
    folder.mkdir(parents=True)
    path = folder / "wl.npz"
    np.savez_compressed(
        path,
        ids=np.array(["b", "a"]),
        semillas=np.array([100]),
        algoritmo=np.array([[[0.9, 0.1], [0.2, 0.8]]], dtype=np.float32),
    )
    manifest = tmp_path / "m.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"archivos": {"final/predicciones/aleatorio/wl.npz": digest}}))
    config = SimpleNamespace(rutas=SimpleNamespace(resultados=tmp_path))
    stored = comun.saved_predictions(config, manifest, "aleatorio", "wl")
    ordered = comun.aligned(stored, pd.Series(["a", "b"]))
    assert ordered.predicted().tolist() == [[1, 0]]
    with pytest.raises(comun.PredictionMismatchError, match="without prediction"):
        comun.aligned(stored, pd.Series(["a", "z"]))
    manifest.write_text(json.dumps({"archivos": {"final/predicciones/aleatorio/wl.npz": "0"}}))
    with pytest.raises(comun.PredictionMismatchError, match="backup"):
        comun.saved_predictions(config, manifest, "aleatorio", "wl")


def test_level_tables_give_the_macro_f1_of_each_level() -> None:
    y, _, first, second = _sample(n=200, k=4)
    rows = pd.DataFrame(
        {
            "y_algoritmo": y,
            "nivel": np.where(np.arange(200) % 2, "mapped", "nativegates"),
            "familia": np.where(y < 2, "f1", "f2"),
        }
    )
    classes = ("a", "b", "c", "d")
    _, macro, confusions, families = por_nivel.level_tables(
        rows, {"gnn": first, "wl": second}, classes, top=3
    )
    for level in ("mapped", "nativegates"):
        mask = rows["nivel"].to_numpy() == level
        expected = comparaciones.f1_macro(comun.confusions(y[mask], first[:, mask], 4)).mean()
        got = macro[(macro["nivel"] == level) & (macro["modelo"] == "gnn")]["f1_macro_media"]
        assert float(got.iloc[0]) == pytest.approx(expected)
    assert (confusions.groupby(["nivel", "modelo"]).size() <= 3).all()
    assert set(families["familia"]) == {"f1", "f2"}


def test_outputs_are_marked_as_post_hoc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import qcclass.versionado as versionado

    monkeypatch.setattr(versionado, "version_stamp", lambda config: {"version_dataset": "v"})
    config = SimpleNamespace(rutas=SimpleNamespace(resultados=tmp_path))
    root = comun.write_outputs(
        config, "Z", "prueba", {"x": 1}, ["texto"], {"t.csv": pd.DataFrame({"a": [1]})}, "abc"
    )
    summary = json.loads((root / comun.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["analisis_posterior"] is True
    assert (summary["nombre"], summary["git_commit"], summary["x"]) == ("Z", "abc", 1)
    report = (root / comun.REPORT_FILE).read_text(encoding="utf-8")
    assert report.startswith("# Análisis posterior Z: prueba")
    assert "no sustituye ninguna cifra de `results/final/`" in report
    assert root == tmp_path / "posterior" / "Z"


def test_a_deterministic_model_shows_no_deviation() -> None:
    assert comun.pct_spread({"media": 0.5, "desviacion": None}) == "50.0 ± —"
    assert comun.pct_spread({"media": 0.5, "desviacion": float("nan")}) == "50.0 ± —"


def test_the_weighted_auroc_matches_sklearn_with_ties_and_weights() -> None:
    from sklearn.metrics import roc_auc_score

    from qcclass.posterior.deteccion_wl import weighted_auroc

    rng = np.random.default_rng(3)
    scores = rng.integers(0, 6, size=80).astype(float)  # many ties
    positive = rng.random(80) < 0.3
    weights = rng.integers(0, 3, size=(4, 80)).astype(float)
    got = weighted_auroc(scores, positive, weights)
    for row, value in zip(weights, got, strict=True):
        assert value == pytest.approx(roc_auc_score(positive, scores, sample_weight=row))


def test_the_auroc_difference_is_centred_on_its_point() -> None:
    from qcclass.posterior.deteccion_wl import auroc_difference

    rng = np.random.default_rng(5)
    positive = rng.random(300) < 0.2
    groups = rng.integers(0, 90, size=300)
    wl = positive + rng.normal(0, 0.8, 300)
    gnn = positive + rng.normal(0, 0.5, (4, 300))
    out = auroc_difference(groups, positive, gnn, wl, resamples=300, seed=1, level=0.95)
    assert out["intervalo"][0] <= out["diferencia"] <= out["intervalo"][1]
    assert out["diferencia"] > 0


def test_the_wl_columns_follow_the_finalist_rule() -> None:
    import scipy.sparse as sp

    from qcclass.posterior.deteccion_wl import select_columns

    dense = np.zeros((10, 6))
    dense[:9, 0] = 1  # in 9 circuits
    dense[:7, 2] = 1  # 7
    dense[:7, 4] = 1  # 7, tie with column 2
    dense[:2, 5] = 1  # 2: below the minimum
    assert select_columns(sp.csr_matrix(dense), 5, 2).tolist() == [0, 2]
    assert select_columns(sp.csr_matrix(dense), 5, 10).tolist() == [0, 2, 4]


@pytest.mark.parametrize("intervals", [True, False])
def test_only_analyses_with_intervals_announce_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intervals: bool
) -> None:
    import qcclass.versionado as versionado

    monkeypatch.setattr(versionado, "version_stamp", lambda config: {})
    config = SimpleNamespace(rutas=SimpleNamespace(resultados=tmp_path))
    root = comun.write_outputs(config, "Z", "t", {}, [], {}, "abc", intervals=intervals)
    report = (root / comun.REPORT_FILE).read_text(encoding="utf-8")
    assert ("intervalos del 95 %" in report) is intervals
    assert ("sin intervalos" in report) is not intervals
