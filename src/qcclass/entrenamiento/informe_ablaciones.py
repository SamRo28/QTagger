"""Table of the ablations (phase 13, ``qcclass informe-ablaciones-gnn``).

Read-only on MLflow: the finished runs of ``experimento_mlflow`` (tags ``variante``,
``protocolo``, ``bloque``, ``semilla``) and the held-out predictions of the reference trial
(seed 1 of the complete model in the cross-validation). Every F1 is recomputed from the
predictions (macro F1, evaluation-only variants out). Writes
``<resultados>/ablaciones/<nombre>/``:

* ``ejecuciones.csv``: every run with its F1 of both heads;
* ``validacion_cruzada.csv``: per ablation, Δ of the algorithm macro F1 (mean over the blocks
  of the ablation minus the mean of the complete seeds), SD(Δ), |Δ|/SD and the reading of the
  rule (:mod:`qcclass.entrenamiento.ablaciones`), Δ of the family macro F1, and the paired
  group bootstrap of seed ``base.seed`` of the ablation against the reference (the held-out
  predictions of the five blocks together; uncertainty of the data);
* ``por_tamano.csv`` (``protocolo_fijo``): mean and standard deviation of the seeds of every
  model, pooled σ_pt over all of them (a model with more than twice σ_pt is marked), Δ,
  SD(Δ) = σ_pt·√(1/n + 1/n), reading, and the paired bootstrap of seed ``base.seed``;
* ``sensibilidad.csv``: the cross-validation reading again **without seed** ``base.seed``
  **of the complete model** (the reference trial, chosen as the best of the search on these
  same blocks, so its F1 is biased upwards: winner's curse): σ and the complete model from
  its fresh seeds only, plus the paired bootstrap of the ablation against each of them;
  ``ganador.csv`` measures that bias block by block;
* ``resumen.json`` (with the commit, the dataset version and the commits of the trainings)
  and ``RESUMEN.md``.

Exploratory analysis; the family F1 of a model without the family loss (λ = 0) is not
interpreted (``—``). Never the test set.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qcclass.circuitos import write_text_atomic
from qcclass.config import EvaluationConfig
from qcclass.data.particiones import CV_PROTOCOL
from qcclass.entrenamiento.ablaciones import (
    COMPLETE,
    OUTPUT_DIR,
    VARIANT_TAG,
    AblationConfig,
    cv_reading,
    delta_sd,
    pooled_sd,
    reading,
)
from qcclass.evaluacion.bootstrap import group_counts, paired_bootstrap
from qcclass.evaluacion.metricas import confusion, scores_from_confusion
from qcclass.evaluacion.predicciones import head_rows
from qcclass.semillas import derive_seed

logger = logging.getLogger(__name__)

HEADS = ("algoritmo", "familia")
RUN_PREDICTIONS = "predicciones.parquet"
SPREAD_FACTOR = 2.0  # a model whose seeds spread more than twice the pooled σ is marked


def head_f1(table: pd.DataFrame, head: str, n_classes: int) -> float:
    """Macro F1 of ``head`` on the rows that count (see ``head_rows``)."""
    rows = head_rows(table, head)
    matrix = confusion(rows[f"y_{head}"], rows[f"pred_{head}"], n_classes)
    return float(scores_from_confusion(matrix)["f1_macro"])


def paired(
    first: pd.DataFrame,
    second: pd.DataFrame,
    head: str,
    n_classes: int,
    evaluation: EvaluationConfig,
    *key: Any,
) -> dict[str, float]:
    """Paired group bootstrap of ``first − second`` on the rows of ``head``.

    Raises:
        ValueError: if the two tables do not hold the same circuits and targets.
    """
    a = head_rows(first, head).sort_values("id").reset_index(drop=True)
    b = head_rows(second, head).sort_values("id").reset_index(drop=True)
    if not a["id"].equals(b["id"]) or not a[f"y_{head}"].equals(b[f"y_{head}"]):
        raise ValueError("the paired bootstrap needs the same circuits and targets")

    def counts(rows: pd.DataFrame):  # noqa: ANN202 - GroupCounts
        return group_counts(
            rows[f"y_{head}"].to_numpy(),
            rows[f"pred_{head}"].to_numpy(),
            rows["group_id"].to_numpy(),
            n_classes,
        )

    return paired_bootstrap(
        counts(a),
        counts(b),
        resamples=evaluation.bootstrap.remuestreos,
        level=evaluation.bootstrap.nivel,
        seed=derive_seed(evaluation.semilla, "ablacion", head, *key),
    )


def collect_runs(client: Any, config: AblationConfig, cache: Path) -> list[dict[str, Any]]:
    """Finished runs of the phase with their predictions (downloaded to ``cache``). When a
    run was repeated, the latest one counts."""
    found = client.get_experiment_by_name(config.mlflow_experiment)
    if found is None:
        return []
    latest: dict[tuple, Any] = {}
    for run in client.search_runs(
        [found.experiment_id], order_by=["attributes.start_time ASC"], max_results=5000
    ):
        tags = run.data.tags
        if run.info.status != "FINISHED" or VARIANT_TAG not in tags:
            continue
        key = (tags[VARIANT_TAG], tags["protocolo"], int(tags["bloque"]), int(tags["semilla"]))
        latest[key] = run
    runs = []
    for (variant, protocol, block, seed), run in sorted(latest.items()):
        path = cache / run.info.run_id / RUN_PREDICTIONS
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download_artifacts(run.info.run_id, RUN_PREDICTIONS, str(path.parent))
        runs.append(
            {
                "variante": variant,
                "protocolo": protocol,
                "bloque": block,
                "semilla": seed,
                "run_id": run.info.run_id,
                "git_commit": run.data.tags.get("git_commit", ""),
                "predicciones": pd.read_parquet(path),
            }
        )
    return runs


def reference_runs(oof: pd.DataFrame, config: AblationConfig) -> list[dict[str, Any]]:
    """The reference trial as seed ``base.seed`` of the complete model in every block."""
    return [
        {
            "variante": COMPLETE,
            "protocolo": CV_PROTOCOL,
            "bloque": int(block),
            "semilla": config.base.seed,
            "run_id": f"referencia:{config.reference['huella']}",
            "predicciones": part.reset_index(drop=True),
        }
        for block, part in oof.groupby("bloque")
    ]


def runs_table(runs: list[dict[str, Any]], n_classes: dict[str, int]) -> pd.DataFrame:
    """One row per run with the macro F1 of both heads."""
    return pd.DataFrame(
        [
            {
                **{k: v for k, v in r.items() if k not in ("predicciones", "git_commit")},
                **{f"f1_{h}": head_f1(r["predicciones"], h, n) for h, n in n_classes.items()},
            }
            for r in runs
        ]
    )


def _predictions(runs: list[dict[str, Any]], variant: str, protocol: str, seed: int):
    parts = [
        r["predicciones"]
        for r in runs
        if r["variante"] == variant and r["protocolo"] == protocol and r["semilla"] == seed
    ]
    return pd.concat(parts, ignore_index=True) if parts else None


def _bootstrap_cells(
    runs: list[dict[str, Any]],
    config: AblationConfig,
    variant: str,
    protocol: str,
    n_classes: dict[str, int],
    evaluation: EvaluationConfig,
) -> dict[str, Any]:
    seed = config.base.seed
    ablation = _predictions(runs, variant, protocol, seed)
    complete = _predictions(runs, COMPLETE, protocol, seed)
    cells: dict[str, Any] = {}
    if ablation is None or complete is None or len(ablation) != len(complete):
        return cells
    for head, n in n_classes.items():
        if head == "familia" and not config.models[variant].family_interpretable:
            continue
        result = paired(ablation, complete, head, n, evaluation, config.name, variant, protocol)
        cells.update({f"bootstrap_{head}_{k}": v for k, v in result.items()})
    return cells


def cv_table(
    config: AblationConfig,
    table: pd.DataFrame,
    runs: list[dict[str, Any]],
    n_classes: dict[str, int],
    evaluation: EvaluationConfig,
    blocks: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rows of the cross-validation table and the rule state."""
    cv = table[table["protocolo"] == CV_PROTOCOL]
    f1 = {
        (r.variante, int(r.bloque), int(r.semilla)): float(r.f1_algoritmo)
        for r in cv.itertuples(index=False)
    }
    state = cv_reading(config, f1, blocks)
    complete = cv[cv["variante"] == COMPLETE].groupby("bloque")["f1_familia"].mean()
    rows = []
    for name, variant in config.variants.items():
        part = cv[cv["variante"] == name]
        rule = state["ablaciones"].get(name)
        row: dict[str, Any] = {
            "variante": name,
            "bloques": int(part["bloque"].nunique()),
            "semillas": rule["semillas"] if rule else None,
            "f1_algoritmo": part["f1_algoritmo"].mean() if len(part) else np.nan,
            "delta_algoritmo": rule["delta"] if rule else np.nan,
            "sd_delta": rule["sd_delta"] if rule else np.nan,
            "razon": rule["razon"] if rule else np.nan,
            "lectura": rule["lectura"] if rule else "pendiente",
        }
        if variant.family_interpretable and rule:
            family = part.groupby("bloque")["f1_familia"].mean()
            row["delta_familia"] = float((family - complete.reindex(family.index)).mean())
        else:
            row["delta_familia"] = np.nan
        row.update(_bootstrap_cells(runs, config, name, CV_PROTOCOL, n_classes, evaluation))
        rows.append(row)
    return pd.DataFrame(rows), state


def fixed_table(
    config: AblationConfig,
    table: pd.DataFrame,
    runs: list[dict[str, Any]],
    n_classes: dict[str, int],
    evaluation: EvaluationConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rows of the fixed-protocol table and its pooled σ_pt."""
    fixed = table[table["protocolo"] == config.fixed_protocol]
    seeds = {
        name: fixed.loc[fixed["variante"] == name, "f1_algoritmo"].tolist()
        for name in config.models
    }
    complete_seeds = len(config.fixed_seeds)
    finished = {n: v for n, v in seeds.items() if len(v) == complete_seeds}
    sigma, freedom = pooled_sd(list(finished.values()))
    state = {"sigma_pt": sigma, "grados_libertad": freedom, "modelos": sorted(finished)}
    base = finished.get(COMPLETE)
    rows = []
    for name, model in config.models.items():
        values = seeds[name]
        family = fixed.loc[fixed["variante"] == name, "f1_familia"]
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        row: dict[str, Any] = {
            "variante": name,
            "semillas": len(values),
            "f1_algoritmo": float(np.mean(values)) if values else np.nan,
            "desviacion": sd,
            "dispersion_alta": bool(sd > SPREAD_FACTOR * sigma) if values else False,
            "f1_familia": float(family.mean())
            if len(family) and model.family_interpretable
            else np.nan,
        }
        if name != COMPLETE:
            if base is not None and name in finished:
                delta = float(np.mean(values) - np.mean(base))
                sd_delta = delta_sd(sigma, len(values), len(base), 1)
                row.update(
                    delta_algoritmo=delta,
                    sd_delta=sd_delta,
                    razon=abs(delta) / sd_delta,
                    lectura=reading(
                        delta, sd_delta, config.noise_threshold, config.effect_threshold
                    ),
                )
            else:
                row["lectura"] = "pendiente"
            row.update(
                _bootstrap_cells(runs, config, name, config.fixed_protocol, n_classes, evaluation)
            )
        rows.append(row)
    return pd.DataFrame(rows), state


def winner_table(config: AblationConfig, table: pd.DataFrame) -> pd.DataFrame:
    """Per block, the F1 of the reference trial (seed ``base.seed`` of the complete model)
    against the mean of the fresh seeds of the complete model, and their difference."""
    cv = table[(table["protocolo"] == CV_PROTOCOL) & (table["variante"] == COMPLETE)]
    rows = []
    for block, part in cv.groupby("bloque"):
        reference = part.loc[part["semilla"] == config.base.seed, "f1_algoritmo"]
        fresh = part.loc[part["semilla"] != config.base.seed, "f1_algoritmo"]
        if reference.empty or fresh.empty:
            continue
        rows.append(
            {
                "bloque": int(block),
                "f1_referencia": float(reference.iloc[0]),
                "f1_semillas_nuevas": float(fresh.mean()),
                "semillas_nuevas": len(fresh),
                "diferencia": float(reference.iloc[0] - fresh.mean()),
            }
        )
    return pd.DataFrame(rows)


def sensitivity_table(
    config: AblationConfig,
    table: pd.DataFrame,
    runs: list[dict[str, Any]],
    n_classes: dict[str, int],
    evaluation: EvaluationConfig,
    blocks: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The cross-validation reading without the reference trial (exploratory sensitivity).

    The complete model keeps only its fresh seeds (``complete_seeds``): σ is pooled over them
    and SD(Δ) uses their number; the ablations are unchanged. The paired group bootstrap of
    the algorithm head compares seed ``base.seed`` of every ablation with each fresh seed of
    the complete model (held-out predictions of the five blocks together)."""
    cv = table[table["protocolo"] == CV_PROTOCOL]
    fresh = cv[~((cv["variante"] == COMPLETE) & (cv["semilla"] == config.base.seed))]
    f1 = {
        (r.variante, int(r.bloque), int(r.semilla)): float(r.f1_algoritmo)
        for r in fresh.itertuples(index=False)
    }
    state = cv_reading(config, f1, blocks)
    state["sin_semilla_completo"] = config.base.seed
    head = "algoritmo"
    rows = []
    for name in config.variants:
        rule = state["ablaciones"].get(name)
        row: dict[str, Any] = {
            "variante": name,
            "semillas": rule["semillas"] if rule else None,
            "delta_algoritmo": rule["delta"] if rule else np.nan,
            "sd_delta": rule["sd_delta"] if rule else np.nan,
            "razon": rule["razon"] if rule else np.nan,
            "lectura": rule["lectura"] if rule else "pendiente",
        }
        ablation = _predictions(runs, name, CV_PROTOCOL, config.base.seed)
        for seed in config.complete_seeds:
            complete = _predictions(runs, COMPLETE, CV_PROTOCOL, seed)
            if ablation is None or complete is None or len(ablation) != len(complete):
                continue
            result = paired(
                ablation,
                complete,
                head,
                n_classes[head],
                evaluation,
                config.name,
                name,
                CV_PROTOCOL,
                "sensibilidad",
                seed,
            )
            row.update({f"bootstrap_s{seed}_{k}": v for k, v in result.items()})
        rows.append(row)
    return pd.DataFrame(rows), state


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _points(value: Any, digits: int = 2, sign: bool = True) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{100 * value:+.{digits}f}" if sign else f"{100 * value:.{digits}f}"


def _interval(row: dict[str, Any], head: str) -> str:
    point = row.get(f"bootstrap_{head}_diferencia")
    if point is None or (isinstance(point, float) and np.isnan(point)):
        return "—"
    return (
        f"{_points(point)} [{_points(row[f'bootstrap_{head}_ic_inf'])}, "
        f"{_points(row[f'bootstrap_{head}_ic_sup'])}]"
    )


def _ratio(value: Any) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.2f}"


def _text(value: Any) -> str:
    """A table cell; missing values (``None`` or NaN, which is truthy) as ``—``."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return "—"
    if isinstance(value, float) and value.is_integer():  # counts become floats next to NaN
        return str(int(value))
    return str(value)


def _seed_interval(row: dict[str, Any], seed: int) -> str:
    point = row.get(f"bootstrap_s{seed}_diferencia")
    if point is None or (isinstance(point, float) and np.isnan(point)):
        return "—"
    return (
        f"{_points(point)} [{_points(row[f'bootstrap_s{seed}_ic_inf'])}, "
        f"{_points(row[f'bootstrap_s{seed}_ic_sup'])}]"
    )


def sensitivity_markdown(config: AblationConfig, figures: dict[str, Any]) -> list[str]:
    """The «Sensibilidad» section of ``RESUMEN.md``."""
    state = figures["estado_sensibilidad"]
    seeds = config.complete_seeds
    names = " y ".join(str(s) for s in seeds)
    base = config.base.seed
    lines = [
        f"## Sensibilidad: validación cruzada sin la semilla {base} del completo",
        "",
        f"La semilla {base} del completo es el intento de referencia de la búsqueda: se eligió "
        "por ser el mejor de todos **en estos mismos bloques**, así que su F1 lleva a favor "
        "parte de la suerte que lo hizo ganar (maldición del ganador) y aleja al completo de "
        "las ablaciones. Aquí el completo son solo sus semillas nuevas "
        f"({names}), entrenadas para esta fase. Es un análisis exploratorio: la lectura "
        "oficial es la de la tabla anterior, con la regla fijada antes de ver resultados. "
        "`por_tamano` no se repite: allí todas las semillas del completo son entrenamientos "
        "nuevos.",
        "",
        f"### Cuánto se separa el intento de referencia de las semillas {names}",
        "",
        f"| Bloque | Semilla {base} (referencia) (%) | Media de {names} (%) "
        "| Diferencia (puntos) |",
        "|---|---|---|---|",
    ]
    winner = figures["ganador"]
    for row in winner.to_dict("records"):
        lines.append(
            f"| {row['bloque']} | {_points(row['f1_referencia'], sign=False)} | "
            f"{_points(row['f1_semillas_nuevas'], sign=False)} | {_points(row['diferencia'])} |"
        )
    if len(winner):
        lines.append(
            f"| media | {_points(winner['f1_referencia'].mean(), sign=False)} | "
            f"{_points(winner['f1_semillas_nuevas'].mean(), sign=False)} | "
            f"{_points(winner['diferencia'].mean())} |"
        )
    official = {r["variante"]: r for r in figures["validacion_cruzada"].to_dict("records")}
    lines += [
        "",
        "### Regla sin la referencia",
        "",
        f"σ (completo, semillas {names}, combinada sobre los bloques, "
        f"{state['grados_libertad']} g. l.) = {_points(state['sigma'], sign=False)} puntos. "
        f"Δ = media sobre los bloques de (ablación − media de las semillas {names} del "
        f"completo); SD(Δ) = σ·√((1/n_ablación + 1/{len(seeds)})/5); mismos umbrales. "
        f"Bootstrap pareado por grupos del algoritmo: semilla {base} de la ablación frente a "
        f"cada semilla nueva del completo, predicciones fuera de bloque de los 5 bloques "
        "juntas.",
        "",
        "| Ablación | Δ oficial (puntos) | Lectura oficial | Δ sin referencia (puntos) "
        "| SD(Δ) | \\|Δ\\|/SD | Lectura sin referencia "
        + "".join(f"| Bootstrap frente a {s} [IC 95 %] " for s in seeds)
        + "|",
        "|---|---|---|---|---|---|---" + "|---" * len(seeds) + "|",
    ]
    for row in figures["sensibilidad"].to_dict("records"):
        first = official.get(row["variante"], {})
        lines.append(
            f"| {row['variante']} | {_points(first.get('delta_algoritmo'))} | "
            f"{_text(first.get('lectura'))} | {_points(row['delta_algoritmo'])} | "
            f"{_points(row['sd_delta'], sign=False)} | {_ratio(row['razon'])} | "
            f"{_text(row['lectura'])} "
            + "".join(f"| {_seed_interval(row, s)} " for s in seeds)
            + "|"
        )
    lines.append("")
    return lines


def summary_markdown(config: AblationConfig, figures: dict[str, Any]) -> str:
    """``RESUMEN.md`` (Spanish, like the other result summaries)."""
    state = figures["estado_cv"]
    fixed_state = figures["estado_fijo"]
    lines = [
        f"# Ablaciones de la GNN: {config.name} (fase 13)",
        "",
        "Análisis exploratorio. **Sin test.** Generado con `qcclass informe-ablaciones-gnn` "
        "(solo lectura de MLflow). Regla fijada el 30-11-2026, antes de ver resultados "
        "(`PLAN_Modelos.md`, fase 13).",
        "",
        "## Validación cruzada (`aleatorio`, 5 bloques)",
        "",
        f"σ (completo, {state['semillas_completo']} semillas por bloque, combinada sobre los "
        f"bloques, {state['grados_libertad']} g. l.) = {_points(state['sigma'], sign=False)} "
        "puntos de F1 macro de algoritmo. Δ = media sobre los bloques de (ablación − media de "
        "las semillas del completo); SD(Δ) = σ·√((1/n_ablación + 1/n_completo)/5). "
        f"|Δ| < {config.noise_threshold:g}·SD: indistinguible del ruido de entrenamiento; "
        f"|Δ| ≥ {config.effect_threshold:g}·SD: efecto; entre medias: dudosa (se añaden "
        "semillas y se reporta lo que salga). Bootstrap pareado por grupos (incertidumbre de "
        f"los datos): semilla {config.base.seed} de la ablación frente al intento de "
        "referencia, predicciones fuera de bloque de los 5 bloques juntas.",
        "",
        "| Ablación | Semillas | F1 alg. (%) | Δ alg. (puntos) | SD(Δ) | \\|Δ\\|/SD | Lectura "
        "| Bootstrap alg. [IC 95 %] | Δ fam. (puntos) | Bootstrap fam. [IC 95 %] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in figures["validacion_cruzada"].to_dict("records"):
        lines.append(
            f"| {row['variante']} | {_text(row['semillas'])} | "
            f"{_points(row['f1_algoritmo'], sign=False)} | {_points(row['delta_algoritmo'])} | "
            f"{_points(row['sd_delta'], sign=False)} | {_ratio(row['razon'])} | "
            f"{row['lectura']} | {_interval(row, 'algoritmo')} | "
            f"{_points(row['delta_familia'])} | {_interval(row, 'familia')} |"
        )
    lines += [
        "",
        f"## `{config.fixed_protocol}` (train → val, {len(config.fixed_seeds)} semillas)",
        "",
        f"σ_pt (combinada de las semillas de los {len(fixed_state['modelos'])} modelos "
        f"terminados, {fixed_state['grados_libertad']} g. l.) = "
        f"{_points(fixed_state['sigma_pt'], sign=False)} puntos; SD(Δ) = σ_pt·√(1/n + 1/n); "
        "mismos umbrales, sin ronda extra. ⚠ = desviación de las semillas mayor que "
        f"{SPREAD_FACTOR:g}·σ_pt. Bootstrap pareado: semilla {config.base.seed} de la ablación "
        "frente a la del completo.",
        "",
        "| Modelo | Semillas | F1 alg. (%) | Desviación | Δ alg. (puntos) | SD(Δ) | \\|Δ\\|/SD "
        "| Lectura | Bootstrap alg. [IC 95 %] | F1 fam. (%) | Bootstrap fam. [IC 95 %] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in figures["por_tamano"].to_dict("records"):
        flag = " ⚠" if row["dispersion_alta"] else ""
        lines.append(
            f"| {row['variante']} | {row['semillas']} | "
            f"{_points(row['f1_algoritmo'], sign=False)} | "
            f"{_points(row['desviacion'], sign=False)}{flag} | "
            f"{_points(row.get('delta_algoritmo'))} | "
            f"{_points(row.get('sd_delta'), sign=False)} | {_ratio(row.get('razon', np.nan))} | "
            f"{_text(row.get('lectura'))} | {_interval(row, 'algoritmo')} | "
            f"{_points(row['f1_familia'], sign=False)} | {_interval(row, 'familia')} |"
        )
    lines += [
        "",
        "Las semillas se comparten entre modelos (empareja las comparaciones); SD(Δ) las trata "
        "como independientes, así que es conservadora. `sin_familia` (λ = 0) no entrena la "
        "cabeza de familia: su F1 de familia no se interpreta (—). El completo no tiene "
        "lectura: es la referencia de las demás filas.",
        "",
        *sensitivity_markdown(config, figures),
        "## Archivos",
        "",
        "`ejecuciones.csv`, `validacion_cruzada.csv`, `por_tamano.csv`, `sensibilidad.csv`, "
        "`ganador.csv`, `resumen.json`.",
        "",
    ]
    return "\n".join(lines)


def build_ablation_report(
    dataset: Any, config: AblationConfig, client: Any, evaluation: EvaluationConfig, blocks: int
) -> Path:
    """Every step of the report (see the module docstring); returns ``RESUMEN.md``."""
    from qcclass.entrenamiento.busqueda_gnn import OOF_FILE
    from qcclass.entrenamiento.gnn_experimento import OUTPUT_DIR as GNN_DIR
    from qcclass.entrenamiento.informe_busqueda import runs_by_fingerprint
    from qcclass.formatos.comun import LabelVocabulary
    from qcclass.seguimiento.mlflow_cliente import git_state
    from qcclass.versionado import LABEL_VOCABULARY_FILE, version_stamp

    results = dataset.rutas.resultados
    huella = config.reference["huella"]
    path = results / GNN_DIR / config.reference["experimento_mlflow"] / huella / OOF_FILE
    if not path.is_file():
        run = runs_by_fingerprint(client, config.reference["experimento_mlflow"]).get(huella)
        if run is None:
            raise ValueError(f"no MLflow run with huella {huella}")
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download_artifacts(run.info.run_id, OOF_FILE, str(path.parent))
    vocabulary = LabelVocabulary.from_json(
        json.loads((dataset.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )
    n_classes = {"algoritmo": len(vocabulary.classes), "familia": len(vocabulary.families)}
    runs = reference_runs(pd.read_parquet(path), config) + collect_runs(
        client, config, results / GNN_DIR / config.name / "mlflow"
    )
    table = runs_table(runs, n_classes)
    cv, state = cv_table(config, table, runs, n_classes, evaluation, blocks)
    fixed, fixed_state = fixed_table(config, table, runs, n_classes, evaluation)
    sensitivity, sensitivity_state = sensitivity_table(
        config, table, runs, n_classes, evaluation, blocks
    )
    winner = winner_table(config, table)
    figures = {
        "validacion_cruzada": cv,
        "por_tamano": fixed,
        "sensibilidad": sensitivity,
        "ganador": winner,
        "estado_cv": state,
        "estado_fijo": fixed_state,
        "estado_sensibilidad": sensitivity_state,
    }
    directory = results / OUTPUT_DIR / config.name
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / "ejecuciones.csv", index=False)
    cv.to_csv(directory / "validacion_cruzada.csv", index=False)
    fixed.to_csv(directory / "por_tamano.csv", index=False)
    sensitivity.to_csv(directory / "sensibilidad.csv", index=False)
    winner.to_csv(directory / "ganador.csv", index=False)
    payload = {
        "exploratorio": True,
        **version_stamp(dataset),
        **git_state(dataset.rutas.raiz),
        "commits_entrenamientos": sorted({r["git_commit"] for r in runs if r.get("git_commit")}),
        "validacion_cruzada": state,
        config.fixed_protocol: fixed_state,
        "sensibilidad": sensitivity_state,
    }
    write_text_atomic(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float) + "\n",
        directory / "resumen.json",
    )
    summary = directory / "RESUMEN.md"
    write_text_atomic(summary_markdown(config, figures), summary)
    return summary


__all__ = [
    "build_ablation_report",
    "collect_runs",
    "cv_table",
    "fixed_table",
    "head_f1",
    "paired",
    "reference_runs",
    "runs_table",
    "sensitivity_markdown",
    "sensitivity_table",
    "summary_markdown",
    "winner_table",
]
