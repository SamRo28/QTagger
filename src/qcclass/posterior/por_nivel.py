"""Post-hoc analysis B: ``por_nivel`` by target level and by class.

``por_nivel`` trains on the ``alg`` and ``indep`` levels and evaluates on ``nativegates`` and
``mapped``. On the rows of its test (exactly those of the final evaluation) and with the
saved predictions of the four models:

* per level and class: support, sensitivity and F1 (GNN: mean ± deviation of 10 seeds);
* per level: macro F1 and the most frequent confusions (true → predicted, mean over seeds);
* per level and family of the true class: accuracy of the algorithm head;
* context: the levels in train, val and test of the protocol (train and val need no permit).

Descriptive only: about 11 rows per class and level.
"""

from typing import Any

import numpy as np
import pandas as pd

from qcclass.posterior import comun

ANALYSIS = "B"


def level_tables(
    rows: pd.DataFrame,
    predicted: dict[str, np.ndarray],
    classes: tuple[str, ...],
    top: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per level: class table, macro F1, confusions and family accuracy (long format)."""
    k = len(classes)
    y = rows["y_algoritmo"].to_numpy()
    class_rows, macro_rows, confusion_rows, family_rows = [], [], [], []
    for level in sorted(rows["nivel"].unique()):
        mask = rows["nivel"].to_numpy() == level
        for model, values in predicted.items():
            cm = comun.confusions(y[mask], values[:, mask], k)
            f1, present = comun.per_class_f1(cm)
            true = cm.sum(axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                sensitivity = np.where(true > 0, np.diagonal(cm, axis1=1, axis2=2) / true, 0.0)
            macro = np.where(present, f1, 0).sum(axis=1) / np.maximum(present.sum(axis=1), 1)
            macro_rows.append(
                {"nivel": level, "modelo": model, "filas": int(mask.sum()), **_spread(macro)}
            )
            for c in np.flatnonzero(present[0]):
                class_rows.append(
                    {
                        "nivel": level,
                        "clase": classes[c],
                        "soporte": int(true[0, c]),
                        "modelo": model,
                        **_spread(f1[:, c], "f1"),
                        **_spread(sensitivity[:, c], "sensibilidad"),
                    }
                )
            mean_cm = cm.mean(axis=0)
            np.fill_diagonal(mean_cm, 0)
            order = np.argsort(-mean_cm, axis=None)[:top]
            for flat in order:
                real, guess = divmod(int(flat), k)
                if mean_cm[real, guess] > 0:
                    confusion_rows.append(
                        {
                            "nivel": level,
                            "modelo": model,
                            "real": classes[real],
                            "predicha": classes[guess],
                            "filas_media": float(mean_cm[real, guess]),
                        }
                    )
            hits = values[:, mask] == y[mask]
            for family in sorted(rows.loc[mask, "familia"].unique()):
                chosen = rows.loc[mask, "familia"].to_numpy() == family
                family_rows.append(
                    {
                        "nivel": level,
                        "familia": family,
                        "modelo": model,
                        "filas": int(chosen.sum()),
                        **_spread(hits[:, chosen].mean(axis=1), "exactitud"),
                    }
                )
    return (
        pd.DataFrame(class_rows),
        pd.DataFrame(macro_rows),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(family_rows),
    )


def _spread(values: np.ndarray, prefix: str = "f1_macro") -> dict[str, float | None]:
    entry = comun.spread(values)
    return {f"{prefix}_media": entry["media"], f"{prefix}_desviacion": entry["desviacion"]}


def level_context(config: Any, splits: Any, protocol: str, test: pd.DataFrame) -> pd.DataFrame:
    """Rows per level in train and val (read without a permit) and in the evaluated test."""
    from qcclass.data.particiones import candidate_rows
    from qcclass.metadatos import METADATA_COLUMNS, read_table
    from qcclass.versionado import split_ids

    table = split_ids(config, protocol, ["train", "val"], experiment=f"posterior.{ANALYSIS}")
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata).drop(columns="solo_evaluacion")
    rows = rows.merge(table, on="id", how="inner", validate="one_to_one")
    rows = rows[~rows["solo_evaluacion"]]
    counts = rows.groupby(["conjunto", "nivel"]).size().rename("filas").reset_index()
    tested = test.groupby("nivel").size().rename("filas").reset_index()
    tested.insert(0, "conjunto", "test")
    return pd.concat([counts, tested], ignore_index=True)


def run(config: Any, splits: Any, settings: comun.PosteriorConfig) -> dict[str, Any]:
    from qcclass.final.datos import vocabulary
    from qcclass.final.ejecutar import counted

    commit = comun.clean_commit(config)
    spec = settings.analyses[ANALYSIS]
    protocol = str(spec["protocolo"])
    classes = tuple(vocabulary(config).classes)
    rows = comun.posterior_rows(config, splits, protocol, ANALYSIS)
    rows = rows[counted(rows, "algoritmo")].reset_index(drop=True)
    predicted = {
        model: comun.aligned(
            comun.saved_predictions(config, settings.manifest, protocol, model), rows["id"]
        ).predicted()
        for model in spec["modelos"]
    }
    per_class, macro, confusions, families = level_tables(
        rows, predicted, classes, int(spec["confusiones"])
    )
    context = level_context(config, splits, protocol, rows)
    summary = {
        "protocolo": protocol,
        "filas": int(len(rows)),
        "modelos": list(spec["modelos"]),
        "contexto_niveles": context.to_dict("records"),
        "f1_macro_por_nivel": macro.to_dict("records"),
    }
    report = render(summary, per_class, macro, confusions, families, context)
    root = comun.write_outputs(
        config,
        ANALYSIS,
        spec["titulo"],
        summary,
        report,
        {
            "por_clase_y_nivel.csv": per_class,
            "f1_macro_por_nivel.csv": macro,
            "confusiones.csv": confusions,
            "por_familia_y_nivel.csv": families,
            "niveles_por_conjunto.csv": context,
        },
        commit,
        intervals=False,
    )
    comun.log_run(config, settings, ANALYSIS)
    return {"raiz": str(root), **summary}


def _cell(mean: float, deviation: float | None) -> str:
    return comun.pct_spread({"media": mean, "desviacion": deviation})


def render(
    summary: dict[str, Any],
    per_class: pd.DataFrame,
    macro: pd.DataFrame,
    confusions: pd.DataFrame,
    families: pd.DataFrame,
    context: pd.DataFrame,
) -> list[str]:
    models = summary["modelos"]
    names = {m: m.upper() for m in models}
    lines = [
        f"Protocolo `{summary['protocolo']}`: {summary['filas']} filas de test (sin variantes "
        "`solo_evaluacion`), las mismas de `results/final/`. Cifras en %; la GNN, media ± "
        "desviación de sus 10 semillas.",
        "",
        "**Niveles de cada conjunto** (filas sin variantes): el modelo se entrena y se valida "
        "en unos niveles y se evalúa en otros.",
        "",
        *comun.markdown_table(
            context.pivot(index="conjunto", columns="nivel", values="filas")
            .fillna(0)
            .astype(int)
            .reset_index()
        ),
        "",
        "**F1 macro por nivel:**",
        "",
    ]
    wide = macro.assign(
        valor=[
            _cell(m, d)
            for m, d in zip(macro["f1_macro_media"], macro["f1_macro_desviacion"], strict=True)
        ]
    ).pivot(index="nivel", columns="modelo", values="valor")[models]
    lines += comun.markdown_table(wide.rename(columns=names).reset_index())
    for level in sorted(per_class["nivel"].unique()):
        part = per_class[per_class["nivel"] == level]
        f1 = part.assign(
            valor=[
                _cell(m, d) for m, d in zip(part["f1_media"], part["f1_desviacion"], strict=True)
            ]
        ).pivot(index=["clase", "soporte"], columns="modelo", values="valor")[models]
        lines += [
            "",
            f"**F1 por clase en `{level}`** (sensibilidad, en `por_clase_y_nivel.csv`):",
            "",
        ]
        lines += comun.markdown_table(f1.rename(columns=names).reset_index())
        for model in models:
            shown = confusions[(confusions["nivel"] == level) & (confusions["modelo"] == model)]
            if shown.empty:
                continue
            lines += [
                "",
                f"Confusiones más frecuentes de {names[model]} en `{level}` "
                "(filas, media de semillas):",
                "",
            ]
            lines += comun.markdown_table(
                shown.assign(filas=[f"{v:.1f}" for v in shown["filas_media"]])[
                    ["real", "predicha", "filas"]
                ]
            )
    fam = families.assign(
        valor=[
            _cell(m, d)
            for m, d in zip(
                families["exactitud_media"], families["exactitud_desviacion"], strict=True
            )
        ]
    ).pivot(index=["nivel", "familia", "filas"], columns="modelo", values="valor")[models]
    lines += ["", "**Exactitud de algoritmo por nivel y familia de la clase real:**", ""]
    lines += comun.markdown_table(fam.rename(columns=names).reset_index())
    return lines
