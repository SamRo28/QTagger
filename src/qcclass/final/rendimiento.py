"""Metrics of every final model (docs/PLAN_ANALISIS.md, sec. 3 and 4).

For one model, protocol and head, on the rows of :func:`qcclass.evaluacion.predicciones.
head_rows` (or the ``solo_evaluacion`` variants, the exploratory table):

* every metric (F1 macro, balanced accuracy, accuracy, top-3, MCC) per seed on the whole
  evaluated set, reported as «media ± desviación (S semillas)» (n - 1; ``None`` for a
  deterministic model, «—» in the report, D4), with the 95 % percentile interval of the mean
  over seeds from the resampling of D3 (groups, then seeds);
* F1, precision and recall per class (mean and deviation over seeds), the confusion matrix
  of every seed, and the breakdowns of :data:`qcclass.evaluacion.informe.BREAKDOWNS` (mean and
  deviation over seeds, without intervals).
"""

from typing import Any

import numpy as np
import pandas as pd

from qcclass.evaluacion.informe import breakdowns
from qcclass.evaluacion.metricas import (
    METRICS,
    confusion,
    per_class,
    scores_from_confusion,
    top_k_hits,
)
from qcclass.final.comparaciones import confusion_metric, group_confusions, model_bootstrap, score

TOP_K_NAME = "exactitud_top{k}"


def spread(values: list[float]) -> dict[str, Any]:
    """Mean and deviation (n - 1) over seeds; ``None`` with a single seed."""
    array = np.asarray(values, dtype=float)
    return {
        "por_semilla": [float(v) for v in array],
        "media": float(np.mean(array)),
        "desviacion": float(np.std(array, ddof=1)) if len(array) > 1 else None,
    }


def head_metrics(
    rows: pd.DataFrame,
    probabilities: np.ndarray,
    head: str,
    class_names: tuple[str, ...],
    *,
    top_k: int,
    resamples: int,
    level: float,
    seed: int,
    with_breakdowns: bool = True,
) -> dict[str, Any]:
    """Every result of one model and head (module docstring). ``rows`` are the counted rows
    (``y_<head>``, ``group_id`` and the breakdown columns); ``probabilities`` is
    ``(S, len(rows), K)``."""
    k = len(class_names)
    y = rows[f"y_{head}"].to_numpy(dtype=int)
    groups = rows["group_id"].to_numpy()
    predicted = probabilities.argmax(axis=-1)
    top_name = TOP_K_NAME.format(k=top_k)
    per_seed: dict[str, list[float]] = {m: [] for m in (*METRICS, top_name)}
    classes: list[list[dict]] = []
    matrices, splits = [], []
    hits = np.zeros(predicted.shape)
    for s in range(predicted.shape[0]):
        matrix = confusion(y, predicted[s], k)
        matrices.append(matrix.tolist())
        for name, value in scores_from_confusion(matrix).items():
            per_seed[name].append(value)
        hits[s] = top_k_hits(y, probabilities[s], top_k)
        per_seed[top_name].append(float(hits[s].mean()) if len(y) else float("nan"))
        classes.append(per_class(matrix, class_names))
        if with_breakdowns:
            splits.append(breakdowns(rows.assign(**{f"pred_{head}": predicted[s]}), head, k))
    names, counts = group_confusions(y, predicted, groups, k)
    index = np.searchsorted(names, groups.astype(str))
    extra = np.zeros((predicted.shape[0], len(names), 2))
    for s in range(predicted.shape[0]):
        np.add.at(extra[s], (index, 0), hits[s])
        np.add.at(extra[s], (index, 1), 1.0)
    stacked = np.concatenate([counts, extra], axis=-1)
    metrics = {m: confusion_metric(score(m), k) for m in METRICS}
    metrics[top_name] = lambda sums: sums[..., k * k] / sums[..., k * k + 1]
    intervals = model_bootstrap(stacked, metrics, resamples=resamples, seed=seed, level=level)
    return {
        "n": int(len(y)),
        "grupos": int(len(np.unique(groups.astype(str)))),
        "semillas": int(predicted.shape[0]),
        "metricas": {
            name: {**spread(values), "intervalo": intervals[name]}
            for name, values in per_seed.items()
        },
        "por_clase": _per_class(classes),
        "matrices_confusion": {"clases": list(class_names), "por_semilla": matrices},
        "desgloses": _breakdowns(splits) if with_breakdowns else {},
    }


def _per_class(per_seed: list[list[dict]]) -> list[dict]:
    rows = []
    for index, first in enumerate(per_seed[0]):
        entry = {"clase": first["clase"], "soporte": first["soporte"]}
        for key in ("f1", "precision", "exhaustividad"):
            values = spread([seed[index][key] for seed in per_seed])
            entry[key] = {"media": values["media"], "desviacion": values["desviacion"]}
        rows.append(entry)
    return rows


def _breakdowns(per_seed: list[dict[str, list[dict]]]) -> dict[str, list[dict]]:
    result = {}
    for name, entries in per_seed[0].items():
        rows = []
        for index, entry in enumerate(entries):
            row = {"valor": entry["valor"], "n": entry["n"]}
            for metric in METRICS:
                values = spread([seed[name][index][metric] for seed in per_seed])
                row[metric] = {"media": values["media"], "desviacion": values["desviacion"]}
            rows.append(row)
        result[name] = rows
    return result


def combined_gnn_sigma(per_protocol: dict[str, list[float]]) -> dict[str, Any]:
    """Sec. 4: the combined σ of the GNN, mean of the between-seed variances (n - 1) of the
    macro F1 of every protocol (context only, it decides nothing)."""
    variances = {p: float(np.var(v, ddof=1)) for p, v in per_protocol.items() if len(v) > 1}
    return {
        "varianzas": variances,
        "sigma": float(np.sqrt(np.mean(list(variances.values())))) if variances else None,
        "grados_libertad": int(sum(len(per_protocol[p]) - 1 for p in variances)),
    }
