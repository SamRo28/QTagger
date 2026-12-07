"""Cross-validation over train + val of ``aleatorio`` with the blocks of ``aleatorio_bloques.csv``.

:func:`load_pool` returns one row per circuit of train + val (evaluation-only variants left
out) with its labels, its targets (``y_algoritmo``, ``y_familia``, codes of
``etiquetas.json``) and its block. Reading goes through :func:`qcclass.versionado.split_ids`,
so the dataset fingerprints are checked and the test set is never touched.

:func:`fold_training` applies, inside the training part of each block, the same balancing as
``balanceo_aleatorio.json`` (``splits.yaml: balanceo``): with ``muestreo`` or ``combinado``
the train groups of every label are capped at ``factor_mediana`` x the median (seeded
sample); with ``ponderacion`` or ``combinado`` the loss weights are inversely proportional to
the remaining train groups of each class (mean 1). The held-out block is always kept whole.

:func:`load_split_fold` gives the same two objects for a protocol with fixed sets (phase 13:
``por_tamano``): train as the training part (already capped when the split was built) and
val as the held-out part, with the loss weights of ``balanceo_<protocol>.json``. Its single
"block" is 0, so the seeds derived from the block are those of block 0. Evaluation-only
variants are left out, as in the cross-validation pool.

:func:`load_final_fold` gives them for a final model (phase 15): train + val of a protocol as
the training part, with the same balancing as a cross-validation block (the groups of every
label capped at ``factor_mediana`` x the median, seeded with ``<protocol>_final``, and
weights from the groups that remain), because the hyperparameters were chosen with that
balancing. There is no held-out part: the "held-out" rows are the training rows themselves,
so the F1 a run reports is a training F1 (sanity check only). The test set is never read.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.data.particiones import (
    CV_PROTOCOL,
    TRAIN,
    VAL,
    balance_path,
    blocks_path,
    candidate_rows,
    cap_train_groups,
    class_weights,
    resolve_cap,
)
from qcclass.formatos.comun import LabelVocabulary
from qcclass.metadatos import METADATA_COLUMNS, read_table
from qcclass.versionado import LABEL_VOCABULARY_FILE, split_ids

HEAD_COLUMNS = {"algoritmo": "clase", "familia": "familia"}  # label column of each head


@dataclass(frozen=True)
class CrossValidationPool:
    """Circuits of train + val with targets and blocks, and the label vocabulary."""

    rows: pd.DataFrame
    vocabulary: LabelVocabulary
    n_blocks: int

    def class_names(self, head: str) -> tuple[str, ...]:
        """Class names of a head, in target-index order."""
        return self.vocabulary.classes if head == "algoritmo" else self.vocabulary.families


@dataclass(frozen=True)
class FoldTraining:
    """Training rows (after the cap) and class weights of one block."""

    block: int
    train_index: np.ndarray
    held_out_index: np.ndarray
    weights: dict[str, dict[str, float]]


def _with_targets(
    rows: pd.DataFrame, config: DatasetConfig
) -> tuple[pd.DataFrame, LabelVocabulary]:
    vocabulary = LabelVocabulary.from_json(
        json.loads((config.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )
    targets = np.array([vocabulary.targets(row) for row in rows.to_dict("records")], dtype=int)
    rows = rows.assign(y_algoritmo=targets[:, 0], y_familia=targets[:, 1])
    return rows.sort_values("id").reset_index(drop=True), vocabulary


def load_split_fold(
    config: DatasetConfig, splits: SplitsConfig, protocol: str, experiment: str
) -> tuple[CrossValidationPool, FoldTraining]:
    """Train and val of a fixed-set protocol as one fold (see the module docstring).

    Raises:
        ValueError: if the protocol is the cross-validation one or a set is empty.
    """
    if protocol == CV_PROTOCOL:
        raise ValueError(f"{CV_PROTOCOL} is trained by blocks (load_pool)")
    table = split_ids(config, protocol, [TRAIN, VAL], experiment=experiment)
    table = table[~table["solo_evaluacion"]]
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata)
    rows = rows.merge(table[["id", "conjunto"]], on="id", how="inner", validate="one_to_one")
    rows, vocabulary = _with_targets(rows, config)
    rows = rows.assign(bloque=np.where(rows["conjunto"] == VAL, 0, 1))
    train = np.flatnonzero((rows["conjunto"] == TRAIN).to_numpy())
    held = np.flatnonzero((rows["conjunto"] == VAL).to_numpy())
    if not len(train) or not len(held):
        raise ValueError(f"{protocol}: empty train or val")
    weights = {}
    if splits.balanceo.modo in ("ponderacion", "combinado"):
        stored = json.loads(balance_path(config, protocol).read_text(encoding="utf-8"))
        weights = stored.get("pesos") or {}
    pool = CrossValidationPool(rows.drop(columns="conjunto"), vocabulary, 1)
    return pool, FoldTraining(block=0, train_index=train, held_out_index=held, weights=weights)


FINAL_SEED_KEY = "final"


def load_final_fold(
    config: DatasetConfig, splits: SplitsConfig, protocol: str, experiment: str
) -> tuple[CrossValidationPool, FoldTraining]:
    """Train + val of ``protocol`` as the training part of a final model (module docstring).

    Raises:
        ValueError: if train + val is empty.
    """
    table = split_ids(config, protocol, [TRAIN, VAL], experiment=experiment)
    table = table[~table["solo_evaluacion"]]
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata)
    rows = rows.merge(table[["id"]], on="id", how="inner", validate="one_to_one")
    if rows.empty:
        raise ValueError(f"{protocol}: empty train + val")
    rows, vocabulary = _with_targets(rows, config)
    rows = rows.assign(bloque=0)
    sets = pd.Series(TRAIN, index=rows.index, dtype=object)
    mode = splits.balanceo.modo
    if mode in ("muestreo", "combinado"):
        cap = resolve_cap(splits, rows, sets)
        sets = cap_train_groups(rows, sets, cap, splits, f"{protocol}_{FINAL_SEED_KEY}")
    weights = class_weights(rows, sets) if mode in ("ponderacion", "combinado") else {}
    train = np.flatnonzero((sets == TRAIN).to_numpy())
    pool = CrossValidationPool(rows, vocabulary, 1)
    return pool, FoldTraining(block=0, train_index=train, held_out_index=train, weights=weights)


def load_pool(config: DatasetConfig, splits: SplitsConfig, experiment: str) -> CrossValidationPool:
    """Train + val of :data:`CV_PROTOCOL` with targets and blocks (see the module docstring).

    Raises:
        ValueError: if a circuit of the pool has no block.
    """
    table = split_ids(config, CV_PROTOCOL, ["train", "val"], experiment=experiment)
    table = table[~table["solo_evaluacion"]]
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata)
    rows = rows[rows["id"].isin(table["id"])]
    blocks = pd.read_csv(blocks_path(config), dtype={"group_id": str, "bloque": int})
    rows = rows.merge(blocks, on="group_id", how="left", validate="many_to_one")
    if rows["bloque"].isna().any():
        missing = rows.loc[rows["bloque"].isna(), "group_id"].unique()[:5].tolist()
        raise ValueError(f"groups of the pool without a block: {missing}")
    rows, vocabulary = _with_targets(rows.assign(bloque=rows["bloque"].astype(int)), config)
    return CrossValidationPool(rows, vocabulary, splits.bloques_cv)


def fold_training(pool: CrossValidationPool, block: int, splits: SplitsConfig) -> FoldTraining:
    """Training rows and class weights of ``block`` (see the module docstring)."""
    rows = pool.rows
    in_train = (rows["bloque"] != block).to_numpy()
    sets = pd.Series(np.where(in_train, TRAIN, None), index=rows.index, dtype=object)
    mode = splits.balanceo.modo
    if mode in ("muestreo", "combinado"):
        cap = resolve_cap(splits, rows, sets)
        sets = cap_train_groups(rows, sets, cap, splits, f"{CV_PROTOCOL}_bloque{block}")
    weights = class_weights(rows, sets) if mode in ("ponderacion", "combinado") else {}
    return FoldTraining(
        block=block,
        train_index=np.flatnonzero((sets == TRAIN).to_numpy()),
        held_out_index=np.flatnonzero(~in_train),
        weights=weights,
    )


def head_index(pool: CrossValidationPool, index: np.ndarray, head: str) -> np.ndarray:
    """Positions of ``index`` whose ``head`` target is a real class (>= 0)."""
    targets = pool.rows[f"y_{head}"].to_numpy()
    return index[targets[index] >= 0]


def sample_weights(
    pool: CrossValidationPool, index: np.ndarray, head: str, fold: FoldTraining
) -> np.ndarray | None:
    """Per-row loss weights of ``head`` for the rows ``index`` (``None`` without weights)."""
    table = fold.weights.get(head)
    if not table:
        return None
    labels = pool.rows[HEAD_COLUMNS[head]].to_numpy()[index]
    return np.array([table.get(label, 1.0) for label in labels], dtype=float)
