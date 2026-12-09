"""Unknown circuits of ``abierto`` (docs/PLAN_ANALISIS.md, sec. 6), per seed.

* **Detector.** Refitted per seed exactly as in the phase 16
  (:func:`qcclass.puesta_a_punto.desconocidos.fit_detector`: class means and Ledoit-Wolf
  covariance on train, quantile on the 2190 known val circuits). Its val thresholds must
  match the ones of the phase 16 (``results/dev/resumen.json``) within the tolerance, and the
  thresholds used are the phase 16 ones: they were fixed there.
* **Rows** (roles of :mod:`.datos`): the known test circuits, the 471 unknowns (without
  ``solo_evaluacion``; the 552 with them in a secondary table) and the -1 test circuits, in a
  row of their own with their rejection rate (D1).
* **Metrics** of every score (Mahalanobis main; maximum probability and energy secondary):
  AUROC with the unknown as positive, false acceptances at the threshold, F1 of the class
  «desconocido» in the 21-class problem (argmax if accepted, «desconocido» otherwise), the
  detection rate of every unknown algorithm; the family accuracy of every unknown algorithm
  with a family (``hhl`` and ``hrs_cumulative_multiplier``), with the family head, detected
  or not.
* **HDBSCAN** (scikit-learn, sec. 6 parameters) on the summary vectors whitened with the
  shared covariance (``x L`` with ``L L^T`` = precision, so euclidean distances are
  Mahalanobis ones), of the evaluated test circuits rejected by the main score: number of
  clusters, noise fraction and purity (sum of the largest algorithm count of every cluster
  over the clustered points), and who the rejected circuits are (true unknowns, known
  circuits rejected by mistake, -1 circuits).

Everything is per seed and reported as «media ± desviación»; the family accuracy and the
detection rates also carry the 95 % interval of the D3 resampling (groups, then seeds).
"""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from qcclass.final.comparaciones import model_bootstrap
from qcclass.final.datos import FAMILY_ONLY, KNOWN, UNKNOWN
from qcclass.final.rendimiento import spread
from qcclass.puesta_a_punto import desconocidos as detector_module

SCORES = ("mahalanobis", "probabilidad_maxima", "energia")
MAIN_SCORE = "mahalanobis"
UNKNOWN_SIGN = {"mahalanobis": 1.0, "probabilidad_maxima": -1.0, "energia": 1.0}


class ThresholdMismatchError(RuntimeError):
    """The refitted detector does not reproduce the thresholds of the phase 16."""


def fixed_detector(
    detector: detector_module.Detector,
    stored: dict[str, float],
    tolerance: float,
    seed: int,
) -> detector_module.Detector:
    """The refitted detector with the thresholds of the phase 16, after checking that the
    refit reproduces them (relative tolerance).

    Raises:
        ThresholdMismatchError: if a refitted threshold differs.
    """
    for name in SCORES:
        new, old = detector.thresholds[name], float(stored[name])
        if abs(new - old) > tolerance * max(abs(old), 1e-12):
            raise ThresholdMismatchError(
                f"seed {seed}: refitted {name} threshold {new:.6g} differs from the phase 16 "
                f"one {old:.6g}: not the same model or data"
            )
    return replace(detector, thresholds={n: float(stored[n]) for n in SCORES})


def whiten(vectors: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Vectors whose euclidean geometry is the Mahalanobis one of ``precision``."""
    return vectors @ np.linalg.cholesky(precision)


def clusters(
    vectors: np.ndarray, algorithms: np.ndarray, settings: dict[str, Any]
) -> dict[str, Any]:
    """HDBSCAN on whitened vectors: clusters, noise and purity (module docstring)."""
    from sklearn.cluster import HDBSCAN

    n = len(vectors)
    if n < int(settings["min_cluster_size"]):
        return {"puntos": n, "grupos": 0, "ruido": 1.0 if n else None, "pureza": None}
    labels = HDBSCAN(
        min_cluster_size=int(settings["min_cluster_size"]),
        min_samples=int(settings["min_samples"]),
        cluster_selection_method=str(settings["cluster_selection_method"]),
        metric="euclidean",
    ).fit_predict(vectors)
    clustered = labels >= 0
    composition = []
    largest = 0
    for label in sorted(set(labels[clustered].tolist())):
        counts = pd.Series(algorithms[labels == label]).value_counts()
        largest += int(counts.iloc[0])
        composition.append({"grupo": int(label), **{str(k): int(v) for k, v in counts.items()}})
    return {
        "puntos": int(n),
        "grupos": len(composition),
        "ruido": float(1 - clustered.mean()),
        "pureza": float(largest / clustered.sum()) if clustered.any() else None,
        "composicion": composition,
    }


def seed_results(
    rows: pd.DataFrame,
    detector: detector_module.Detector,
    logits: np.ndarray,
    family_logits: np.ndarray,
    vectors: np.ndarray,
    n_classes: int,
    hdbscan: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Every metric of one seed and the per-circuit table (scores, acceptance, family)."""
    values = detector_module.scores(detector, vectors, logits)
    accepted = detector_module.accepted(detector, values)
    role = rows["papel"].to_numpy()
    main = role == UNKNOWN
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    known = (role == KNOWN) & regular
    unknown = main & regular
    minus_one = (role == FAMILY_ONLY) & regular
    algorithms = rows["algoritmo"].to_numpy()
    predicted = logits.argmax(axis=1)
    family_predicted = family_logits.argmax(axis=1)
    result: dict[str, Any] = {"por_puntuacion": {}}
    for name in SCORES:
        ok = accepted[name]
        labels = np.r_[np.zeros(known.sum()), np.ones(unknown.sum())]
        oriented = UNKNOWN_SIGN[name] * np.r_[values[name][known], values[name][unknown]]
        both = known.any() and unknown.any()
        y_true = np.r_[rows["y_algoritmo"].to_numpy()[known], np.full(unknown.sum(), n_classes)]
        y_pred = np.where(ok, predicted, n_classes)
        y_pred = np.r_[y_pred[known], y_pred[unknown]]
        hits = np.sum((y_true == n_classes) & (y_pred == n_classes))
        denominator = np.sum(y_true == n_classes) + np.sum(y_pred == n_classes)
        result["por_puntuacion"][name] = {
            "auroc": float(roc_auc_score(labels, oriented)) if both else None,
            "falsos_aceptados": float(ok[unknown].mean()) if unknown.any() else None,
            "aceptados_conocidos": float(ok[known].mean()) if known.any() else None,
            "f1_desconocido": float(2 * hits / denominator) if denominator else 0.0,
            "rechazo_solo_familia": float(1 - ok[minus_one].mean()) if minus_one.any() else None,
            "deteccion_por_algoritmo": {
                str(a): float(1 - ok[unknown & (algorithms == a)].mean())
                for a in sorted(set(algorithms[unknown]))
            },
            "secundaria_con_variantes": {
                "desconocidos": int(main.sum()),
                "falsos_aceptados": float(ok[main].mean()) if main.any() else None,
                "deteccion_por_algoritmo": {
                    str(a): float(1 - ok[main & (algorithms == a)].mean())
                    for a in sorted(set(algorithms[main]))
                },
            },
        }
    with_family = unknown & (rows["y_familia"].to_numpy() >= 0)
    result["acierto_familia"] = {
        str(a): float(
            (family_predicted == rows["y_familia"].to_numpy())[
                with_family & (algorithms == a)
            ].mean()
        )
        for a in sorted(set(algorithms[with_family]))
    }
    rejected = (known | unknown | minus_one) & ~accepted[MAIN_SCORE]
    result["rechazados_mahalanobis"] = {  # who the clustered circuits really are
        "desconocidos": int((rejected & unknown).sum()),
        "conocidos": int((rejected & known).sum()),
        "solo_familia": int((rejected & minus_one).sum()),
    }
    result["agrupacion"] = clusters(
        whiten(vectors[rejected], detector.precision), algorithms[rejected], hdbscan
    )
    table = pd.DataFrame(
        {
            "id": rows["id"],
            "papel": role,
            "algoritmo": algorithms,
            **{f"puntuacion_{n}": values[n] for n in SCORES},
            **{f"aceptado_{n}": accepted[n] for n in SCORES},
            "prediccion_algoritmo": predicted,
            "prediccion_familia": family_predicted,
        }
    )
    return result, table


def _rates_interval(
    tables: list[pd.DataFrame],
    rows: pd.DataFrame,
    mask: np.ndarray,
    success: list[np.ndarray],
    *,
    resamples: int,
    seed: int,
) -> list[float] | None:
    """95 % interval (groups, then seeds) of a rate over the rows of ``mask``."""
    if not mask.any():
        return None
    groups = rows["group_id"].to_numpy().astype(str)[mask]
    names, index = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(success), len(names), 2))
    for s, values in enumerate(success):
        np.add.at(counts[s], (index, 0), values[mask].astype(float))
        np.add.at(counts[s], (index, 1), 1.0)
    rate = {"tasa": lambda sums: sums[..., 0] / sums[..., 1]}
    return model_bootstrap(counts, rate, resamples=resamples, seed=seed)["tasa"]


def aggregate(
    per_seed: list[dict[str, Any]],
    tables: list[pd.DataFrame],
    rows: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Mean ± deviation over seeds of every metric, with the intervals of the module
    docstring."""
    from qcclass.semillas import derive_seed

    summary: dict[str, Any] = {"semillas": len(per_seed), "por_puntuacion": {}}
    role = rows["papel"].to_numpy()
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    unknown = (role == UNKNOWN) & regular
    algorithms = rows["algoritmo"].to_numpy()
    for name in SCORES:
        first = per_seed[0]["por_puntuacion"][name]
        entry: dict[str, Any] = {}
        for key in ("auroc", "falsos_aceptados", "aceptados_conocidos", "f1_desconocido"):
            values = [s["por_puntuacion"][name][key] for s in per_seed]
            entry[key] = spread(values) if None not in values else None
        values = [s["por_puntuacion"][name]["rechazo_solo_familia"] for s in per_seed]
        entry["rechazo_solo_familia"] = spread(values) if None not in values else None
        entry["deteccion_por_algoritmo"] = {}
        for algorithm in first["deteccion_por_algoritmo"]:
            detected = [~t[f"aceptado_{name}"].to_numpy(dtype=bool) for t in tables]
            entry["deteccion_por_algoritmo"][algorithm] = {
                **spread(
                    [
                        s["por_puntuacion"][name]["deteccion_por_algoritmo"][algorithm]
                        for s in per_seed
                    ]
                ),
                "circuitos": int((unknown & (algorithms == algorithm)).sum()),
                "intervalo": _rates_interval(
                    tables,
                    rows,
                    unknown & (algorithms == algorithm),
                    detected,
                    resamples=resamples,
                    seed=derive_seed(seed, "deteccion", name, algorithm),
                ),
            }
        secondary = first["secundaria_con_variantes"]
        entry["secundaria_con_variantes"] = {
            "desconocidos": secondary["desconocidos"],
            "falsos_aceptados": spread(
                [
                    s["por_puntuacion"][name]["secundaria_con_variantes"]["falsos_aceptados"]
                    for s in per_seed
                ]
            ),
            "deteccion_por_algoritmo": {
                a: spread(
                    [
                        s["por_puntuacion"][name]["secundaria_con_variantes"][
                            "deteccion_por_algoritmo"
                        ][a]
                        for s in per_seed
                    ]
                )
                for a in secondary["deteccion_por_algoritmo"]
            },
        }
        summary["por_puntuacion"][name] = entry
    family = {}
    y_family = rows["y_familia"].to_numpy()
    for algorithm in per_seed[0]["acierto_familia"]:
        mask = unknown & (algorithms == algorithm) & (y_family >= 0)
        hits = [t["prediccion_familia"].to_numpy() == y_family for t in tables]
        family[algorithm] = {
            **spread([s["acierto_familia"][algorithm] for s in per_seed]),
            "circuitos": int(mask.sum()),
            "grupos": int(rows.loc[mask, "group_id"].nunique()),
            "intervalo": _rates_interval(
                tables,
                rows,
                mask,
                hits,
                resamples=resamples,
                seed=derive_seed(seed, "familia", algorithm),
            ),
        }
    summary["acierto_familia"] = family
    summary["rechazados_mahalanobis"] = {
        key: spread([s["rechazados_mahalanobis"][key] for s in per_seed])
        for key in ("desconocidos", "conocidos", "solo_familia")
    }
    clustering = [s["agrupacion"] for s in per_seed]
    summary["agrupacion"] = {
        key: spread([c[key] for c in clustering])
        if None not in [c[key] for c in clustering]
        else {"por_semilla": [c[key] for c in clustering], "media": None, "desviacion": None}
        for key in ("puntos", "grupos", "ruido", "pureza")
    }
    summary["agrupacion"]["composicion_por_semilla"] = [
        c.get("composicion", []) for c in clustering
    ]
    return summary
