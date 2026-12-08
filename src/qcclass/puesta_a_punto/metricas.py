"""Metrics of an importance against the characteristic block (pre-registration, sec. 5.3).

Per circuit, with ``in_block`` marking the gates of its characteristic block:

* :func:`auroc`: how well the importance separates the block from the other gates
  (Mann-Whitney; ties count 0.5).
* :func:`precision_at_k`: with ``k`` = gates of the block, the fraction of the ``k`` most
  important gates that are in the block, as the expected value over a random order of the
  ties (so a constant importance gives ``k / n``).
* References (:func:`references`): a random importance (AUROC 0.5, precision = block size /
  gates, exactly) and «all the CNOT» (1 for ``cx``, 0 for the rest), plus the exploratory
  «every gate of an instruction on two or more qubits».

:func:`aggregate`: mean per class and macro mean over the classes present, with a percentile
interval from a bootstrap of the groups (``group_id``): each resample draws as many groups as
there are, with replacement; a class absent from a resample is left out of its macro mean.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CHUNK = 500


def auroc(scores: np.ndarray, in_block: np.ndarray) -> float:
    """AUROC of ``scores`` for the gates of the block (ties 0.5); NaN without both kinds."""
    in_block = np.asarray(in_block, dtype=bool)
    positives, negatives = int(in_block.sum()), int((~in_block).sum())
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(scores)
    u = ranks[in_block].sum() - positives * (positives + 1) / 2
    return float(u / (positives * negatives))


def precision_at_k(scores: np.ndarray, in_block: np.ndarray) -> float:
    """Expected precision in the first ``k`` = block size, ties in random order."""
    scores = np.asarray(scores, dtype=float)
    in_block = np.asarray(in_block, dtype=bool)
    k = int(in_block.sum())
    if not k:
        return float("nan")
    threshold = np.sort(scores)[::-1][k - 1]
    above = scores > threshold
    tied = scores == threshold
    hits = in_block[above].sum()
    remaining = k - int(above.sum())
    if remaining:
        hits += remaining * in_block[tied].sum() / tied.sum()
    return float(hits / k)


def references(
    names: Sequence[str], in_block: np.ndarray, multi_qubit_instruction: np.ndarray
) -> dict[str, tuple[float, float]]:
    """(AUROC, precision) of the references of one circuit (module docstring)."""
    in_block = np.asarray(in_block, dtype=bool)
    cnot = np.array([name == "cx" for name in names], dtype=float)
    wide = np.asarray(multi_qubit_instruction, dtype=float)
    return {
        "aleatoria": (0.5, float(in_block.mean())),
        "todas_cnot": (auroc(cnot, in_block), precision_at_k(cnot, in_block)),
        "instrucciones_multicubit": (auroc(wide, in_block), precision_at_k(wide, in_block)),
    }


def aggregate(
    table: pd.DataFrame,
    value: str,
    *,
    resamples: int,
    level: float,
    seed: int,
) -> dict:
    """Per-class means, macro mean and its group-bootstrap interval of ``table[value]``
    (columns ``clase``, ``group_id`` and ``value``; NaN rows are left out)."""
    rows = table[["clase", "group_id", value]].dropna()
    if rows.empty:
        return {"n": 0, "por_clase": {}, "macro": float("nan"), "intervalo": [None, None]}
    classes = sorted(rows["clase"].unique())
    groups = sorted(rows["group_id"].unique())
    g = pd.Categorical(rows["group_id"], categories=groups).codes
    c = pd.Categorical(rows["clase"], categories=classes).codes
    sums = np.zeros((len(groups), len(classes)))
    counts = np.zeros((len(groups), len(classes)))
    np.add.at(sums, (g, c), rows[value].to_numpy(dtype=float))
    np.add.at(counts, (g, c), 1)
    per_class = sums.sum(axis=0) / counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    macros = []
    for start in range(0, resamples, CHUNK):
        size = min(CHUNK, resamples - start)
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=size)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = (weights @ sums) / (weights @ counts)
        macros.append(np.nanmean(means, axis=1))
    macros = np.concatenate(macros)
    tail = (1 - level) / 2
    return {
        "n": int(len(rows)),
        "circuitos_por_clase": {
            k: int(v) for k, v in zip(classes, counts.sum(axis=0), strict=True)
        },
        "por_clase": {k: float(v) for k, v in zip(classes, per_class, strict=True)},
        "macro": float(np.mean(per_class)),
        "intervalo": [float(np.quantile(macros, tail)), float(np.quantile(macros, 1 - tail))],
    }
