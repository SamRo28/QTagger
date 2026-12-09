"""Comparisons of the phase 17 (docs/PLAN_ANALISIS.md, sec. 2), literally.

* :func:`paired_d3`: the paired bootstrap of 2.1 (D3). Per replicate, the same multinomial
  group counts for both models; the seeds of each model resampled with replacement,
  independently (a deterministic model, one seed, has no seed step); the metric of every
  drawn seed from its weighted confusion matrix; the difference of the two means. Point
  estimate without resampling; 95 % and 90 % percentile intervals; two-sided p-value with
  the +1 of 2.1: ``p = min(1, 2 min(p-, p+))``, ``p- = (1 + #{d <= 0}) / (B + 1)``,
  ``p+ = (1 + #{d >= 0}) / (B + 1)``.
* :func:`model_bootstrap`: the same resampling for one model (the interval of a figure of a
  model with seeds, sec. 3 and D4).
* :func:`statistical_verdict`, :func:`practical_verdict` and :data:`FINAL_PHRASES`: the two
  verdicts of 2.3 and the six fixed sentences.

Metrics are functions of a batch of confusion matrices ``(..., K, K)``:
:func:`f1_macro` (over the present classes) and :func:`f1_subset` (S-c: the mean F1 of some
classes, from the confusion matrix of every row).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from qcclass.evaluacion.bootstrap import holm
from qcclass.evaluacion.metricas import scores_from_confusion

CHUNK = 250  # replicates per batch
Metric = Callable[[np.ndarray], np.ndarray]

SUPERIOR, INFERIOR, NO_DIFFERENCE = "superior", "inferior", "sin diferencia significativa"
EQUIVALENT, NOT_EQUIVALENT = "equivalente", "no equivalente"
FINAL_PHRASES = {  # 2.3, fixed beforehand
    (SUPERIOR, NOT_EQUIVALENT): "superior",
    (SUPERIOR, EQUIVALENT): "superior, pero equivalente en la práctica",
    (INFERIOR, NOT_EQUIVALENT): "inferior",
    (INFERIOR, EQUIVALENT): "inferior, pero equivalente en la práctica",
    (NO_DIFFERENCE, EQUIVALENT): "equivalente",
    (NO_DIFFERENCE, NOT_EQUIVALENT): "no concluyente",
}


def f1_macro(matrices: np.ndarray) -> np.ndarray:
    """Macro F1 over the classes present in each matrix."""
    return score("f1_macro")(matrices)


def f1_subset(classes: Sequence[int]) -> Metric:
    """Mean F1 of ``classes`` (those present), from confusion matrices of every row."""
    chosen = np.asarray(sorted(classes), dtype=int)

    def metric(matrices: np.ndarray) -> np.ndarray:
        cm = np.asarray(matrices, dtype=float)
        true = cm.sum(axis=-1)[..., chosen]
        predicted = cm.sum(axis=-2)[..., chosen]
        hits = np.diagonal(cm, axis1=-2, axis2=-1)[..., chosen]
        present = true > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.where(present, 2 * hits / (true + predicted), 0.0)
            return np.where(
                present.sum(axis=-1) > 0, f1.sum(axis=-1) / present.sum(axis=-1), np.nan
            )

    return metric


@dataclass(frozen=True)
class SeededPredictions:
    """Predictions of one model on the evaluated rows: ``(S, n)`` predicted classes (one
    row per seed; ``S = 1`` for a deterministic model)."""

    name: str
    predictions: np.ndarray

    @property
    def seeds(self) -> int:
        return int(self.predictions.shape[0])


def group_confusions(
    y_true: np.ndarray, predictions: np.ndarray, groups: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Group names and per-seed, per-group confusion counts ``(S, G, K*K)``."""
    names, index = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    predictions = np.atleast_2d(predictions)
    counts = np.zeros((predictions.shape[0], len(names), n_classes * n_classes))
    cell_true = np.asarray(y_true, dtype=int) * n_classes
    for s, row in enumerate(predictions):
        np.add.at(counts[s], (index, cell_true + np.asarray(row, dtype=int)), 1)
    return names, counts


def _per_seed(
    counts: np.ndarray, weights: np.ndarray, n_classes: int, metric: Metric
) -> np.ndarray:
    """Metric of every seed under every weight vector: ``(C, S)``."""
    matrices = np.einsum("cg,sgk->csk", weights, counts)
    return metric(matrices.reshape(*matrices.shape[:2], n_classes, n_classes))


def _weighted(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.einsum("cg,sgk->csk", weights, counts)


def _draw_seeds(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mean over ``S`` seeds drawn with replacement (per replicate); one seed: itself."""
    replicates, seeds = values.shape
    if seeds == 1:
        return values[:, 0]
    drawn = rng.integers(0, seeds, size=(replicates, seeds))
    return np.take_along_axis(values, drawn, axis=1).mean(axis=1)


def _p_value(differences: np.ndarray) -> float:
    b = len(differences)
    below = (1 + int(np.sum(differences <= 0))) / (b + 1)
    above = (1 + int(np.sum(differences >= 0))) / (b + 1)
    return float(min(1.0, 2 * min(below, above)))


def _percentiles(values: np.ndarray, level: float) -> list[float]:
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return [float(low), float(high)]


def paired_d3(
    y_true: np.ndarray,
    groups: np.ndarray,
    first: SeededPredictions,
    second: SeededPredictions,
    *,
    n_classes: int,
    metric: Metric = f1_macro,
    resamples: int,
    seed: int,
    levels: Sequence[float] = (0.95, 0.90),
) -> dict:
    """Difference ``first - second`` with the algorithm D3 (module docstring)."""
    names, counts_a = group_confusions(y_true, first.predictions, groups, n_classes)
    _, counts_b = group_confusions(y_true, second.predictions, groups, n_classes)
    full = np.ones((1, len(names)))
    point_a = _per_seed(counts_a, full, n_classes, metric)[0]
    point_b = _per_seed(counts_b, full, n_classes, metric)[0]
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, resamples, CHUNK):
        size = min(CHUNK, resamples - start)
        weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=size)
        weights = weights.astype(float)
        mean_a = _draw_seeds(_per_seed(counts_a, weights, n_classes, metric), rng)
        mean_b = _draw_seeds(_per_seed(counts_b, weights, n_classes, metric), rng)
        differences.append(mean_a - mean_b)
    values = np.concatenate(differences)
    return {
        "modelo": first.name,
        "rival": second.name,
        "semillas": [first.seeds, second.seeds],
        "grupos": int(len(names)),
        "filas": int(len(y_true)),
        "valor_modelo": float(np.mean(point_a)),
        "valor_rival": float(np.mean(point_b)),
        "diferencia": float(np.mean(point_a) - np.mean(point_b)),
        "intervalos": {f"{round(100 * lv)}": _percentiles(values, lv) for lv in levels},
        "p_valor": _p_value(values),
        "remuestreos": int(resamples),
        "semilla_bootstrap": int(seed),
    }


def model_bootstrap(
    counts: np.ndarray,
    metrics: dict[str, Callable[[np.ndarray], np.ndarray]],
    *,
    resamples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, list[float]]:
    """Percentile interval of the mean over seeds of every metric of one model, with the
    resampling of D3 (groups, then seeds with replacement). ``counts`` is ``(S, G, D)``:
    per-seed, per-group additive counts (a flattened confusion matrix, top-k hits...); each
    metric maps the weighted sums ``(C, S, D)`` to ``(C, S)``. The seed draw is shared by
    the metrics of one replicate."""
    rng = np.random.default_rng(seed)
    groups = counts.shape[1]
    values: dict[str, list[np.ndarray]] = {name: [] for name in metrics}
    for start in range(0, resamples, CHUNK):
        size = min(CHUNK, resamples - start)
        weights = rng.multinomial(groups, np.full(groups, 1 / groups), size=size).astype(float)
        sums = _weighted(counts, weights)
        seeds = counts.shape[0]
        drawn = (
            np.zeros((size, 1), dtype=int)
            if seeds == 1
            else rng.integers(0, seeds, size=(size, seeds))
        )
        for name, metric in metrics.items():
            per_seed = metric(sums)
            values[name].append(np.take_along_axis(per_seed, drawn, axis=1).mean(axis=1))
    return {name: _percentiles(np.concatenate(parts), level) for name, parts in values.items()}


def confusion_metric(metric: Metric, n_classes: int) -> Callable[[np.ndarray], np.ndarray]:
    """A confusion-matrix metric over the first ``K*K`` columns of weighted counts."""

    def apply(sums: np.ndarray) -> np.ndarray:
        cells = sums[..., : n_classes * n_classes]
        return metric(cells.reshape(*cells.shape[:-1], n_classes, n_classes))

    return apply


def score(name: str) -> Metric:
    """One metric of :func:`scores_from_confusion` as a batch metric."""

    def metric(matrices: np.ndarray) -> np.ndarray:
        k = matrices.shape[-1]
        values = scores_from_confusion(matrices.reshape(-1, k, k))[name]
        return np.asarray(values, dtype=float).reshape(matrices.shape[:-2])

    return metric


def statistical_verdict(p_value: float, difference: float, alpha: float) -> str:
    """2.3, verdict 1 (``p_value`` is p̃ in C1-C3 and the unadjusted p elsewhere)."""
    if p_value < alpha:
        return SUPERIOR if difference > 0 else INFERIOR if difference < 0 else NO_DIFFERENCE
    return NO_DIFFERENCE


def practical_verdict(interval_90: Sequence[float], margin: float) -> str:
    """2.3, verdict 2: equivalent if the whole 90 % interval lies in ``[-margin, margin]``."""
    low, high = interval_90
    return EQUIVALENT if -margin <= low and high <= margin else NOT_EQUIVALENT


def verdicts(result: dict, p_used: float, *, alpha: float, margin: float) -> dict:
    """Both verdicts, the final sentence and whether a «GNN > rival» hypothesis holds."""
    statistical = statistical_verdict(p_used, result["diferencia"], alpha)
    practical = practical_verdict(result["intervalos"]["90"], margin)
    hypothesis = (
        "confirmada"
        if statistical == SUPERIOR
        else "rechazada en la dirección contraria"
        if statistical == INFERIOR
        else "no confirmada"
    )
    return {
        "veredicto_estadistico": statistical,
        "veredicto_practico": practical,
        "frase_final": FINAL_PHRASES[(statistical, practical)],
        "hipotesis": hypothesis,
    }


def holm_family(results: dict[str, dict]) -> dict[str, float]:
    """Holm-adjusted p-values of a family (2.1), by id."""
    ids = list(results)
    return dict(zip(ids, holm([results[i]["p_valor"] for i in ids]), strict=True))
