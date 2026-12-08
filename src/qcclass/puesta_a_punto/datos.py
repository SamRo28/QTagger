"""The circuits of the phase 16: train and val of ``abierto``, nothing else.

:func:`load_sets` is the only way this package reads the splits: it asks
:func:`qcclass.versionado.split_ids` for :data:`ALLOWED_SETS` and checks that no other set
came back, so neither the test set nor the unknown circuits can be read by mistake (they are
also protected by ``split_ids`` itself).

* ``train``: every train circuit of ``abierto`` with an algorithm class (means and covariance
  of the unknown detector, sec. 6).
* ``conocidos_val``: val circuits with an algorithm class, without evaluation-only variants
  (2190 circuits: the threshold of the unknown detector, sec. 6, D1).
* ``variantes_val``: the labelled (F7, ``etiquetada``) variants of val with an algorithm class
  (explainability, sec. 5). Family-only variants (-1) have no class to explain.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.data.particiones import TRAIN, VAL, candidate_rows
from qcclass.formatos.comun import NO_LABEL, UNKNOWN, LabelVocabulary
from qcclass.metadatos import METADATA_COLUMNS, read_table
from qcclass.versionado import LABEL_VOCABULARY_FILE, split_ids

ALLOWED_SETS = (TRAIN, VAL)


class ForbiddenSetError(RuntimeError):
    """A set other than train and val reached the phase 16."""


@dataclass(frozen=True)
class TuningSets:
    """The three groups of rows of the phase 16 and the label vocabulary."""

    train: pd.DataFrame
    known_val: pd.DataFrame
    variants_val: pd.DataFrame
    vocabulary: LabelVocabulary


def load_sets(
    config: DatasetConfig, splits: SplitsConfig, protocol: str, experiment: str
) -> TuningSets:
    """Rows of train and val of ``protocol`` with ``y_algoritmo`` (see the module docstring).

    Raises:
        ForbiddenSetError: if any row is not of train or val, or val holds an unknown.
    """
    table = split_ids(config, protocol, list(ALLOWED_SETS), experiment=experiment)
    if extra := sorted(set(table["conjunto"]) - set(ALLOWED_SETS)):
        raise ForbiddenSetError(f"sets {extra} reached the phase 16")
    vocabulary = LabelVocabulary.from_json(
        json.loads((config.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata)
    rows = rows.drop(columns="solo_evaluacion").merge(
        table, on="id", how="inner", validate="one_to_one"
    )
    targets = [vocabulary.targets(row)[0] for row in rows.to_dict("records")]
    rows = rows.assign(y_algoritmo=targets).sort_values("id").reset_index(drop=True)
    if (rows["y_algoritmo"] == UNKNOWN).any():
        names = sorted(rows.loc[rows["y_algoritmo"] == UNKNOWN, "algoritmo"].unique())
        raise ForbiddenSetError(f"unknown algorithms {names} in train/val of {protocol}")
    labelled = rows["y_algoritmo"] != NO_LABEL
    train = rows[(rows["conjunto"] == TRAIN) & ~rows["solo_evaluacion"] & labelled]
    val = rows["conjunto"] == VAL
    known = rows[val & ~rows["solo_evaluacion"] & labelled]
    variants = rows[val & rows["solo_evaluacion"] & labelled]
    return TuningSets(
        train.reset_index(drop=True),
        known.reset_index(drop=True),
        variants.reset_index(drop=True),
        vocabulary,
    )


def gate_labels(config: DatasetConfig, circuit_id: str) -> list[str]:
    """F7 label of every node of a labelled variant (F4 node order)."""
    path = config.rutas.gate_labels / f"{circuit_id}.json"
    return list(json.loads(path.read_text(encoding="utf-8"))["etiquetas"])


def raw_path(config: DatasetConfig, row: dict) -> Path:
    """QPY of the original (F1) circuit of a row."""
    from qcclass.circuitos import qpy_path

    return qpy_path(config.rutas.raiz / row["ruta_raw"])
