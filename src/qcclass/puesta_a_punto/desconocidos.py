"""Unknown detector of ``abierto`` fixed on val (pre-registration, sec. 6). No unknown is read.

Per seed, on the summary vectors of its model (the input of the heads):

* **Mahalanobis (main):** one mean per algorithm class and a shared covariance with
  Ledoit-Wolf shrinkage, both from the train circuits of ``abierto``; score = distance to the
  nearest class (high = unknown).
* **Maximum probability** of the algorithm head (high = known) and **energy**
  ``-logsumexp(logits)`` with T = 1 (high = unknown), as secondary scores.
* **Threshold:** the quantile that accepts ``aceptacion`` (95 %) of the known val circuits
  with an algorithm class (2190): the ``aceptacion`` quantile of the distances and energies,
  the ``1 - aceptacion`` quantile of the maximum probability.

:func:`fit_detector` returns everything phase 17 needs to score test circuits with the
threshold fixed here.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class Detector:
    """Means, precision and thresholds of one seed."""

    classes: np.ndarray  # class index of every row of ``means``
    means: np.ndarray
    precision: np.ndarray
    thresholds: dict[str, float]
    acceptance: float

    def mahalanobis(self, vectors: np.ndarray) -> np.ndarray:
        """Distance to the nearest class mean."""
        best = np.full(len(vectors), np.inf)
        for mean in self.means:  # one class at a time keeps the memory small
            centred = vectors - mean
            squared = np.einsum("nd,de,ne->n", centred, self.precision, centred)
            best = np.minimum(best, np.sqrt(np.maximum(squared, 0)))
        return best


def scores(detector: Detector, vectors: np.ndarray, logits: np.ndarray) -> dict[str, np.ndarray]:
    """The three scores of every circuit."""
    return {
        "mahalanobis": detector.mahalanobis(vectors),
        "probabilidad_maxima": softmax(logits, axis=1).max(axis=1),
        "energia": -logsumexp(logits, axis=1),
    }


def fit_detector(
    train_vectors: np.ndarray,
    train_classes: np.ndarray,
    val_vectors: np.ndarray,
    val_logits: np.ndarray,
    acceptance: float,
) -> tuple[Detector, dict[str, np.ndarray]]:
    """Detector of one seed and the scores of the known val circuits (module docstring)."""
    present = np.unique(train_classes)
    means = np.stack([train_vectors[train_classes == c].mean(axis=0) for c in present])
    centred = train_vectors - means[np.searchsorted(present, train_classes)]
    precision = LedoitWolf().fit(centred).precision_
    detector = Detector(present, means, precision, {}, acceptance)
    val_scores = scores(detector, val_vectors, val_logits)
    thresholds = {
        "mahalanobis": float(np.quantile(val_scores["mahalanobis"], acceptance)),
        "probabilidad_maxima": float(
            np.quantile(val_scores["probabilidad_maxima"], 1 - acceptance)
        ),
        "energia": float(np.quantile(val_scores["energia"], acceptance)),
    }
    return Detector(present, means, precision, thresholds, acceptance), val_scores


def accepted(detector: Detector, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Whether each circuit is accepted as known by each score."""
    t = detector.thresholds
    return {
        "mahalanobis": values["mahalanobis"] <= t["mahalanobis"],
        "probabilidad_maxima": values["probabilidad_maxima"] >= t["probabilidad_maxima"],
        "energia": values["energia"] <= t["energia"],
    }
