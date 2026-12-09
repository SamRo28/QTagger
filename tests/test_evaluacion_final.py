"""Phase 17 (``qcclass evaluar-final``): the pieces fixed by the pre-registration."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qcclass.final import comparaciones as cmp
from qcclass.final import desconocidos as unk
from qcclass.final.configuracion import load_final_evaluation_config
from qcclass.final.datos import FAMILY_ONLY, KNOWN, UNKNOWN
from qcclass.final.rendimiento import head_metrics
from qcclass.puesta_a_punto.desconocidos import Detector
from qcclass.versionado import PREREGISTRATION_TAG

K = 3


def _toy(seed: int = 0, n_groups: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), 3).astype(str)
    y = rng.integers(0, K, size=len(groups))
    return y, groups


def _noisy(y: np.ndarray, flips: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pred = y.copy()
    flip = rng.random(len(y)) < flips
    pred[flip] = (pred[flip] + 1) % K
    return pred


def _reference_d3(y, groups, a, b, resamples, seed):
    """Algorithm 2.1 written replicate by replicate (one replicate per chunk)."""
    names, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)

    def metric(pred, weights):
        cm = np.zeros((K, K))
        for row in range(len(y)):
            cm[y[row], pred[row]] += weights[index[row]]
        return cmp.f1_macro(cm[None])[0]

    out = []
    for _ in range(resamples):
        w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=1)[0]
        means = []
        for model in (a, b):
            values = [metric(p, w) for p in model]
            if len(model) == 1:
                means.append(values[0])
            else:
                drawn = rng.integers(0, len(model), size=(1, len(model)))[0]
                means.append(np.mean([values[i] for i in drawn]))
        out.append(means[0] - means[1])
    return np.array(out)


def test_d3_matches_the_algorithm_replicate_by_replicate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmp, "CHUNK", 1)  # same random draws, in the same order
    y, groups = _toy()
    a = np.stack([_noisy(y, 0.2, s) for s in range(3)])
    b = _noisy(y, 0.4, 9)[None]
    result = cmp.paired_d3(
        y,
        groups,
        cmp.SeededPredictions("gnn", a),
        cmp.SeededPredictions("wl", b),
        n_classes=K,
        resamples=40,
        seed=7,
    )
    reference = _reference_d3(y, groups, a, b, 40, 7)
    assert result["intervalos"]["95"] == pytest.approx(list(np.percentile(reference, [2.5, 97.5])))
    assert result["intervalos"]["90"] == pytest.approx(list(np.percentile(reference, [5, 95])))
    point_a = np.mean([cmp.f1_macro(_cm(y, p)[None])[0] for p in a])
    assert result["diferencia"] == pytest.approx(point_a - cmp.f1_macro(_cm(y, b[0])[None])[0])


def _cm(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((K, K))
    np.add.at(cm, (y, pred), 1)
    return cm


def test_p_value_adds_one_on_both_tails() -> None:
    y, groups = _toy()
    perfect = cmp.SeededPredictions("a", y[None])
    wrong = cmp.SeededPredictions("b", ((y + 1) % K)[None])
    better = cmp.paired_d3(y, groups, perfect, wrong, n_classes=K, resamples=99, seed=1)
    assert better["p_valor"] == pytest.approx(2 * 1 / 100)  # every d_b > 0: (1 + 0)/(B + 1)
    same = cmp.paired_d3(y, groups, perfect, perfect, n_classes=K, resamples=99, seed=1)
    assert same["p_valor"] == 1.0 and same["diferencia"] == 0.0  # same w_b for both models
    assert same["intervalos"]["95"] == [0.0, 0.0]


def test_holm_and_both_verdicts_with_the_six_sentences() -> None:
    adjusted = cmp.holm_family(
        {"C1": {"p_valor": 0.01}, "C2": {"p_valor": 0.04}, "C3": {"p_valor": 0.03}}
    )
    assert adjusted == pytest.approx({"C1": 0.03, "C2": 0.06, "C3": 0.06})
    cases = {
        (0.01, 0.02, (0.015, 0.025)): "superior",
        (0.01, 0.005, (0.002, 0.008)): "superior, pero equivalente en la práctica",
        (0.01, -0.02, (-0.025, -0.015)): "inferior",
        (0.01, -0.005, (-0.008, -0.002)): "inferior, pero equivalente en la práctica",
        (0.5, 0.001, (-0.006, 0.008)): "equivalente",
        (0.5, 0.001, (-0.012, 0.014)): "no concluyente",
    }
    for (p, d, ci), phrase in cases.items():
        result = cmp.verdicts(
            {"diferencia": d, "intervalos": {"90": ci}}, p, alpha=0.05, margin=0.01
        )
        assert result["frase_final"] == phrase
    assert (
        cmp.verdicts(
            {"diferencia": 0.02, "intervalos": {"90": [0.01, 0.03]}}, 0.05, alpha=0.05, margin=0.01
        )["veredicto_estadistico"]
        == cmp.NO_DIFFERENCE
    )
    assert set(cmp.FINAL_PHRASES.values()) == set(cases.values())


def test_f1_of_some_classes_uses_the_confusion_of_every_row() -> None:
    cm = np.array([[5, 1, 0], [2, 3, 1], [0, 4, 4]], dtype=float)
    f1 = [2 * cm[i, i] / (cm[i].sum() + cm[:, i].sum()) for i in range(3)]
    assert cmp.f1_subset([0, 2])(cm[None])[0] == pytest.approx((f1[0] + f1[2]) / 2)


def test_the_configuration_is_the_preregistered_one(repo_root: Path) -> None:
    settings = load_final_evaluation_config(
        repo_root / "configs/experimentos/evaluacion_final.yaml", repo_root
    )
    assert settings.tag == PREREGISTRATION_TAG == "preregistro-v1.1"
    boot = settings.bootstrap
    assert (boot.resamples, boot.level, boot.equivalence_level, boot.margin, boot.alpha) == (
        10000,
        0.95,
        0.90,
        0.01,
        0.05,
    )
    main = {c.id: (c.model, c.rival, c.protocol, c.rows) for c in settings.main}
    assert main == {
        "C1": ("gnn", "wl", "aleatorio", "todas"),
        "C2": ("gnn", "wl", "por_tamano", "todas"),
        "C3": ("gnn", "e7", "aleatorio", "todas"),
    }
    secondary = {c.id: (c.protocol, c.rows, c.classes) for c in settings.secondary}
    assert secondary == {
        "S-a": ("por_nivel", "todas", None),
        "S-b": ("aleatorio", "mapped", None),
        "S-c": ("aleatorio", "todas", "clases_angulos"),
    }
    assert all((c.model, c.rival) == ("gnn", "wl") for c in settings.secondary)
    table = pd.read_csv(settings.angle_classes)
    assert int(table["incluida"].sum()) == 12
    assert settings.unknowns.expected_unknowns == 471
    assert settings.unknowns.expected_families == {
        "hhl": "qft_fase",
        "hrs_cumulative_multiplier": "aritmetica",
    }
    assert settings.unknowns.hdbscan == {
        "min_cluster_size": 10,
        "min_samples": 5,
        "cluster_selection_method": "eom",
    }
    assert settings.without_family_head == ("oraculos_no_vistos",)
    assert settings.explainability.protocol == "aleatorio"


def test_whitening_gives_the_mahalanobis_geometry() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 4))
    covariance = np.cov(rng.normal(size=(50, 4)), rowvar=False)
    precision = np.linalg.inv(covariance)
    white = unk.whiten(a, precision)
    diff = a[0] - a[1]
    assert np.sum((white[0] - white[1]) ** 2) == pytest.approx(diff @ precision @ diff)


def test_thresholds_are_the_phase_16_ones_after_the_check() -> None:
    detector = Detector(
        np.arange(2),
        np.zeros((2, 2)),
        np.eye(2),
        {"mahalanobis": 10.0, "probabilidad_maxima": 0.9, "energia": -5.0},
        0.95,
    )
    stored = {"mahalanobis": 10.000001, "probabilidad_maxima": 0.9, "energia": -5.0}
    fixed = unk.fixed_detector(detector, stored, 1e-3, 100)
    assert fixed.thresholds["mahalanobis"] == 10.000001
    with pytest.raises(unk.ThresholdMismatchError):
        unk.fixed_detector(detector, {**stored, "energia": -4.0}, 1e-3, 100)


def test_unknown_metrics_of_one_seed() -> None:
    # 4 known (classes 0/1), 3 unknown, 1 family-only; vectors far from the means = unknown
    rows = pd.DataFrame(
        {
            "id": list("abcdefgh"),
            "group_id": list("abcdefgh"),
            "papel": [KNOWN] * 4 + [UNKNOWN] * 3 + [FAMILY_ONLY],
            "solo_evaluacion": [False] * 8,
            "algoritmo": ["x", "x", "y", "y", "hhl", "hhl", "qwalk", "adder"],
            "y_algoritmo": [0, 0, 1, 1, -2, -2, -2, -1],
            "y_familia": [0, 0, 1, 1, 1, 1, -2, 0],
        }
    )
    vectors = np.array([[0, 0], [0.1, 0], [5, 5], [5.1, 5], [20, 0], [0, 20], [1, 0.5], [30, 30]])
    detector = Detector(
        np.arange(2),
        np.array([[0, 0], [5, 5]]),
        np.eye(2),
        {"mahalanobis": 2.0, "probabilidad_maxima": 0.0, "energia": 1e9},
        0.95,
    )
    logits = np.array([[5, 0], [5, 0], [0, 5], [0, 5], [5, 0], [0, 5], [5, 0], [5, 0]], float)
    families = np.array([[5, 0], [5, 0], [0, 5], [0, 5], [0, 5], [5, 0], [5, 0], [5, 0]], float)
    result, table = unk.seed_results(
        rows,
        detector,
        logits,
        families,
        vectors,
        2,
        {"min_cluster_size": 10, "min_samples": 5, "cluster_selection_method": "eom"},
    )
    main = result["por_puntuacion"]["mahalanobis"]
    assert main["falsos_aceptados"] == pytest.approx(1 / 3)  # qwalk sits near class 0
    assert main["deteccion_por_algoritmo"] == {"hhl": 1.0, "qwalk": 0.0}
    assert main["rechazo_solo_familia"] == 1.0
    assert main["auroc"] == 1.0  # its score is still above every known one
    # 21-class problem here: 3 classes; unknown predicted for the 2 hhl, true unknowns 3
    assert main["f1_desconocido"] == pytest.approx(2 * 2 / (3 + 2))
    assert result["acierto_familia"] == {"hhl": 0.5}  # family head, detected or not
    assert result["agrupacion"]["grupos"] == 0  # fewer points than min_cluster_size
    assert list(table["aceptado_mahalanobis"]) == [True] * 4 + [False, False, True, False]
    # rejected: the two hhl (true unknowns) and the -1 circuit; no known one by mistake
    assert result["rechazados_mahalanobis"] == {
        "desconocidos": 2,
        "conocidos": 0,
        "solo_familia": 1,
    }


def test_model_metrics_report_mean_and_deviation_over_seeds() -> None:
    y, groups = _toy()
    rows = pd.DataFrame({"y_algoritmo": y, "group_id": groups})
    probabilities = np.stack([np.eye(K)[_noisy(y, f, s)] for s, f in ((1, 0.1), (2, 0.3))])
    result = head_metrics(
        rows,
        probabilities,
        "algoritmo",
        ("a", "b", "c"),
        top_k=2,
        resamples=200,
        level=0.95,
        seed=3,
        with_breakdowns=False,
    )
    f1 = result["metricas"]["f1_macro"]
    assert len(f1["por_semilla"]) == 2 and f1["desviacion"] is not None
    assert f1["intervalo"][0] <= f1["media"] <= f1["intervalo"][1]
    single = head_metrics(
        rows,
        probabilities[:1],
        "algoritmo",
        ("a", "b", "c"),
        top_k=2,
        resamples=50,
        level=0.95,
        seed=3,
        with_breakdowns=False,
    )
    assert single["metricas"]["f1_macro"]["desviacion"] is None  # «—» (D4)
    expected = np.mean([y[i] in np.argsort(-probabilities[0][i])[:2] for i in range(len(y))])
    assert single["metricas"]["exactitud_top2"]["media"] == pytest.approx(expected)


def test_a_relaunch_continues_the_unfinished_run(tmp_path: Path) -> None:
    from qcclass.final.ejecutar import REPORT_FILE, execution_label, start_execution

    first = start_execution(tmp_path)
    assert not first["continuacion"] and execution_label(first) == first["id"]
    again = start_execution(tmp_path)  # no report yet: the same run, resumed
    assert again["id"] == first["id"] and len(again["lanzamientos"]) == 2
    assert execution_label(again) == f"{first['id']} (continuación)"
    (tmp_path / REPORT_FILE).write_text("done")
    assert start_execution(tmp_path)["id"] != first["id"]  # finished: a new run


def test_the_phase_16_report_is_rendered_from_its_versioned_summary(repo_root: Path) -> None:
    import json

    from qcclass.puesta_a_punto.ejecutar import render_report

    root = repo_root / "results/dev"
    summary = json.loads((root / "resumen.json").read_text(encoding="utf-8"))
    report = render_report(summary)
    assert report == (root / "RESUMEN.md").read_text(encoding="utf-8")
    assert "gradientes_integrados: no localiza el bloque" in report
    assert "## Motivos (bien clasificados)" in report


def test_the_final_report_is_rendered_from_its_versioned_summary(repo_root: Path) -> None:
    """``results/final/RESUMEN.md`` comes from ``resumen.json`` and every motif link opens a
    versioned drawing."""
    import json
    import re

    from qcclass.final.ejecutar import EXPLAIN_DIR
    from qcclass.final.informe import EXPLAIN_LINKS, render_report

    assert EXPLAIN_LINKS == EXPLAIN_DIR
    root = repo_root / "results/final"
    summary = json.loads((root / "resumen.json").read_text(encoding="utf-8"))
    report = render_report(summary)
    assert report == (root / "RESUMEN.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+\.svg)\)", report)
    assert len(links) == 120
    assert all((root / link).is_file() for link in links)
