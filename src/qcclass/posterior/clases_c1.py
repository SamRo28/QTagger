"""Post-hoc analysis C: which classes explain the difference of C1 (GNN − WL, ``aleatorio``).

The macro F1 is the mean over the classes present, so the difference splits exactly into one
**contribution** per class, ``(F1 GNN − F1 WL) / K``, whose sum is d̂. Every contribution
gets a 95 % interval with the resampling of D3 (groups, then seeds with replacement), shared
by all the classes of a replicate. Also: the contribution of every class for every GNN seed
(which classes carry the spread between seeds) and the rows where the two models disagree.
The rows and the predictions are exactly those of C1 in the final evaluation.
"""

from typing import Any

import numpy as np
import pandas as pd

from qcclass.final import comparaciones
from qcclass.posterior import comun

ANALYSIS = "C"


def contribution(matrices: np.ndarray) -> np.ndarray:
    """``(..., K)`` contribution of every class to the macro F1 of ``(..., K, K)``."""
    f1, present = comun.per_class_f1(matrices)
    count = present.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(present, f1 / np.maximum(count, 1), 0.0)


def contribution_intervals(
    y_true: np.ndarray,
    groups: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    n_classes: int,
    resamples: int,
    seed: int,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Point contribution difference ``first − second`` per class and its interval
    ``(K, 2)``, with the D3 resampling (one group draw and one seed draw per model and
    replicate, shared by the classes)."""
    _, counts_a = comparaciones.group_confusions(y_true, first, groups, n_classes)
    _, counts_b = comparaciones.group_confusions(y_true, second, groups, n_classes)
    n_groups = counts_a.shape[1]

    def per_seed(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:  # (C, S, K)
        sums = np.einsum("cg,sgk->csk", weights, counts)
        return contribution(sums.reshape(*sums.shape[:2], n_classes, n_classes))

    def draw(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:  # (C, K)
        replicates, seeds, _ = values.shape
        if seeds == 1:
            return values[:, 0]
        index = rng.integers(0, seeds, size=(replicates, seeds))
        return np.take_along_axis(values, index[..., None], axis=1).mean(axis=1)

    full = np.ones((1, n_groups))
    point = per_seed(counts_a, full)[0].mean(axis=0) - per_seed(counts_b, full)[0].mean(axis=0)
    rng = np.random.default_rng(seed)
    parts = []
    for start in range(0, resamples, comparaciones.CHUNK):
        size = min(comparaciones.CHUNK, resamples - start)
        weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=size)
        weights = weights.astype(float)
        a = draw(per_seed(counts_a, weights), rng)
        b = draw(per_seed(counts_b, weights), rng)
        parts.append(a - b)
    values = np.concatenate(parts)
    tail = (1 - level) / 2 * 100
    return point, np.percentile(values, [tail, 100 - tail], axis=0).T


def disagreements(
    rows: pd.DataFrame,
    gnn: np.ndarray,
    rival: np.ndarray,
    classes: tuple[str, ...],
    majority: int,
) -> pd.DataFrame:
    """Rows where one model is right and the other wrong: the GNN counts as wrong when at
    least ``majority`` of its seeds fail, and as right when at least ``majority`` succeed."""
    y = rows["y_algoritmo"].to_numpy()
    hits = (gnn == y).sum(axis=0)
    seeds = gnn.shape[0]
    gnn_wrong = hits <= seeds - majority
    gnn_right = hits >= majority
    rival_right = rival[0] == y
    mode = np.array([np.bincount(col, minlength=len(classes)).argmax() for col in gnn.T])
    chosen = (gnn_wrong & rival_right) | (gnn_right & ~rival_right)
    table = rows.loc[
        chosen, ["id", "algoritmo", "familia", "nivel", "n_qubits", "n_puertas", "group_id"]
    ].copy()
    table.insert(1, "acierta", np.where(rival_right[chosen], "WL", "GNN"))
    table["aciertos_gnn"] = hits[chosen]
    table["prediccion_gnn"] = [classes[i] for i in mode[chosen]]
    table["prediccion_wl"] = [classes[i] for i in rival[0][chosen]]
    return table.sort_values(["acierta", "algoritmo", "id"]).reset_index(drop=True)


def run(config: Any, splits: Any, settings: comun.PosteriorConfig) -> dict[str, Any]:
    from qcclass.config import load_evaluation_config
    from qcclass.final.configuracion import load_final_evaluation_config
    from qcclass.final.datos import vocabulary
    from qcclass.final.ejecutar import counted
    from qcclass.semillas import derive_seed

    commit = comun.clean_commit(config)
    spec = settings.analyses[ANALYSIS]
    final = load_final_evaluation_config(settings.final_evaluation, config.rutas.raiz)
    evaluation = load_evaluation_config(settings.evaluation)
    comparison = next(c for c in final.main if c.id == spec["comparacion"])
    labels = vocabulary(config)
    classes = tuple(labels.classes)
    rows = comun.posterior_rows(config, splits, comparison.protocol, ANALYSIS)
    rows = rows[counted(rows, "algoritmo")].reset_index(drop=True)
    first = comun.aligned(
        comun.saved_predictions(config, settings.manifest, comparison.protocol, comparison.model),
        rows["id"],
    ).predicted()
    second = comun.aligned(
        comun.saved_predictions(config, settings.manifest, comparison.protocol, comparison.rival),
        rows["id"],
    ).predicted()
    y = rows["y_algoritmo"].to_numpy()
    k = len(classes)
    point, interval = contribution_intervals(
        y,
        rows["group_id"].to_numpy(),
        first,
        second,
        n_classes=k,
        resamples=final.bootstrap.resamples,
        seed=derive_seed(evaluation.semilla, "posterior", ANALYSIS, comparison.id),
        level=final.bootstrap.level,
    )
    stored = _final_difference(config, comparison.id)
    if abs(point.sum() - stored) > 1e-9:
        raise ValueError(f"the contributions add up to {point.sum()}, C1 says {stored}")
    cm_a = comun.confusions(y, first, k)
    cm_b = comun.confusions(y, second, k)
    f1_a, present = comun.per_class_f1(cm_a)
    f1_b, _ = comun.per_class_f1(cm_b)
    seed_contributions = contribution(cm_a) - contribution(cm_b).mean(axis=0)
    shown = np.flatnonzero(present[0])
    per_class = pd.DataFrame(
        {
            "clase": [classes[c] for c in shown],
            "soporte": cm_a[0].sum(axis=1)[shown].astype(int),
            "f1_gnn_media": f1_a[:, shown].mean(axis=0),
            "f1_gnn_desviacion": f1_a[:, shown].std(axis=0, ddof=1),
            "f1_wl": f1_b[0, shown],
            "aportacion": point[shown],
            "aportacion_ic_bajo": interval[shown, 0],
            "aportacion_ic_alto": interval[shown, 1],
            "aportacion_desviacion_entre_semillas": seed_contributions[:, shown].std(
                axis=0, ddof=1
            ),
        }
    ).sort_values("aportacion")
    by_seed = pd.DataFrame(
        seed_contributions[:, shown],
        columns=[classes[c] for c in shown],
        index=pd.Index(
            [
                int(s)
                for s in comun.saved_predictions(
                    config, settings.manifest, comparison.protocol, comparison.model
                ).seeds
            ],
            name="semilla",
        ),
    ).reset_index()
    rows_out = disagreements(rows, first, second, classes, int(spec["mayoria_semillas"]))
    summary = {
        "comparacion": comparison.id,
        "protocolo": comparison.protocol,
        "modelo": comparison.model,
        "rival": comparison.rival,
        "filas": int(len(rows)),
        "grupos": int(rows["group_id"].nunique()),
        "clases_presentes": int(len(shown)),
        "diferencia": float(point.sum()),
        "diferencia_final": stored,
        "remuestreos": final.bootstrap.resamples,
        "por_clase": per_class.to_dict("records"),
        "desacuerdos": {
            "gnn_falla_wl_acierta": int((rows_out["acierta"] == "WL").sum()),
            "gnn_acierta_wl_falla": int((rows_out["acierta"] == "GNN").sum()),
            "mayoria_semillas": int(spec["mayoria_semillas"]),
        },
    }
    report = render(summary, per_class, rows_out)
    root = comun.write_outputs(
        config,
        ANALYSIS,
        spec["titulo"],
        summary,
        report,
        {
            "por_clase.csv": per_class,
            "aportacion_por_semilla.csv": by_seed,
            "desacuerdos.csv": rows_out,
        },
        commit,
    )
    comun.log_run(config, settings, ANALYSIS)
    return {"raiz": str(root), **summary}


def _final_difference(config: Any, comparison: str) -> float:
    import json

    summary = json.loads(
        (config.rutas.resultados / comun.FINAL_DIR / comun.SUMMARY_FILE).read_text("utf-8")
    )
    return float(summary["comparaciones"]["principales"][comparison]["diferencia"])


def render(summary: dict[str, Any], per_class: pd.DataFrame, rows: pd.DataFrame) -> list[str]:
    points = 100.0
    table = pd.DataFrame(
        {
            "Clase": per_class["clase"],
            "Filas": per_class["soporte"],
            "F1 GNN": [
                f"{points * m:.1f} ± {points * d:.1f}"
                for m, d in zip(
                    per_class["f1_gnn_media"], per_class["f1_gnn_desviacion"], strict=True
                )
            ],
            "F1 WL": [f"{points * v:.1f}" for v in per_class["f1_wl"]],
            "Aportación a d̂ (puntos)": [f"{points * v:+.2f}" for v in per_class["aportacion"]],
            "IC 95 %": [
                f"{points * lo:+.2f} a {points * hi:+.2f}"
                for lo, hi in zip(
                    per_class["aportacion_ic_bajo"], per_class["aportacion_ic_alto"], strict=True
                )
            ],
            "Desv. de la aportación entre semillas (puntos)": [
                f"{points * v:.2f}" for v in per_class["aportacion_desviacion_entre_semillas"]
            ],
        }
    )
    counts = summary["desacuerdos"]
    lines = [
        f"Comparación {summary['comparacion']} (`{summary['protocolo']}`, "
        f"{summary['modelo'].upper()} − {summary['rival'].upper()}): "
        f"{summary['filas']} filas, {summary['grupos']} grupos, "
        f"{summary['clases_presentes']} clases.",
        "",
        "La F1 macro es la media sobre las clases presentes, así que d̂ se reparte exactamente "
        "en una aportación por clase, (F1 GNN − F1 WL) / K. "
        f"Suma de las aportaciones: **{points * summary['diferencia']:+.2f} puntos** "
        f"(d̂ de C1 en `results/final/`: {points * summary['diferencia_final']:+.2f}).",
        "",
        "Clases ordenadas de la que más resta a la que más suma. F1 de la GNN: media ± "
        "desviación entre semillas. Última columna: desviación entre las 10 semillas de la "
        "aportación de la clase, en puntos de F1 macro (la de cada semilla, en "
        "`aportacion_por_semilla.csv`).",
        "",
        *comun.markdown_table(table),
        "",
        f"Filas en desacuerdo (la GNN falla o acierta cuando al menos "
        f"{counts['mayoria_semillas']} de sus semillas lo hacen): la GNN falla y WL acierta en "
        f"**{counts['gnn_falla_wl_acierta']}**; la GNN acierta y WL falla en "
        f"**{counts['gnn_acierta_wl_falla']}**. Lista completa en `desacuerdos.csv`; la "
        "aportación de cada clase en cada semilla, en `aportacion_por_semilla.csv`.",
        "",
    ]
    if len(rows):
        shown = rows.groupby(["acierta", "algoritmo"]).size().rename("filas").reset_index()
        lines += ["Desacuerdos por modelo que acierta y clase real:", ""]
        lines += comun.markdown_table(shown)
    return lines
