"""``RESUMEN.md`` of the phase 17 (Spanish, as every report)."""

import math
from typing import Any

from qcclass.evaluacion.metricas import METRICS

EXPLAIN_LINKS = "explicabilidad"  # = ejecutar.EXPLAIN_DIR: where the motif drawings are
MODEL_ORDER = ("gnn", "wl", "f3", "e7")
MODEL_NAMES = {"gnn": "GNN", "wl": "WL", "f3": "F3", "e7": "E7"}
METRIC_NAMES = {
    "f1_macro": "F1 macro",
    "exactitud_balanceada": "Exactitud balanceada",
    "exactitud": "Exactitud",
    "mcc": "MCC",
}
SCORE_NAMES = {
    "mahalanobis": "Mahalanobis (principal)",
    "probabilidad_maxima": "Probabilidad máxima",
    "energia": "Energía",
}


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if _missing(value) else f"{100 * value:.{digits}f}"


def _mean_sd(entry: dict[str, Any] | None, digits: int = 1) -> str:
    """«media ± desviación» in percentage points («—» for a deterministic model, D4)."""
    if entry is None:
        return "—"
    return f"{_pct(entry['media'], digits)} ± {_pct(entry['desviacion'], digits)}"


def _interval(values: list[float] | None, digits: int = 1) -> str:
    if not values or any(_missing(v) for v in values):
        return "—"
    return f"{_pct(values[0], digits)} a {_pct(values[1], digits)}"


def _p(value: float | None) -> str:
    return "—" if _missing(value) else f"{value:.4f}"


def _models(by_model: dict[str, Any]) -> list[str]:
    return sorted(by_model, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))


def _comparison_lines(results: dict[str, dict], kind: str) -> list[str]:
    if kind == "principales":
        header = (
            "| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | "
            "IC 95 % | "
            "IC 90 % | p | p̃ (Holm) | Estadístico | Práctico | Frase final | Hipótesis |"
        )
    elif kind == "secundarias":
        header = (
            "| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | "
            "IC 95 % | "
            "IC 90 % | p (sin ajustar) | Estadístico | Práctico | Frase final | Hipótesis |"
        )
    else:
        header = (
            "| Id | Protocolo | Comparación | Grupos | F1 modelo | F1 rival | d̂ (puntos) | "
            "IC 95 % | "
            "IC 90 % | p (sin ajustar) |"
        )
    columns = header.count("|") - 1
    lines = [header, "|" + "---|" * columns]
    for result in results.values():
        name = f"{MODEL_NAMES.get(result['modelo'], result['modelo'])} − "
        name += MODEL_NAMES.get(result["rival"], result["rival"])
        if result["filas_usadas"] == "mapped":
            name += " (filas `mapped`)"
        if result.get("clases"):
            name += f" ({len(result['clases'])} clases)"
        cells = [
            result["id"],
            f"`{result['protocolo']}`",
            name,
            str(result["grupos"]),
            _pct(result["valor_modelo"]),
            _pct(result["valor_rival"]),
            _pct(result["diferencia"], 2),
            _interval(result["intervalos"]["95"], 2),
            _interval(result["intervalos"]["90"], 2),
            _p(result["p_valor"]),
        ]
        if kind == "principales":
            cells.append(_p(result["p_ajustado_holm"]))
        if kind != "exploratorias":
            cells += [
                result["veredicto_estadistico"],
                result["veredicto_practico"],
                f"**«{result['frase_final']}»**",
                result["hipotesis"],
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _metric_lines(by_model: dict[str, Any], head: str, top_name: str) -> list[str]:
    lines = [
        "| Modelo | Semillas | n | F1 macro | IC 95 % | Exactitud balanceada | Exactitud | "
        f"Top-{top_name[-1]} | MCC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in _models(by_model):
        entry = by_model[model].get(head)
        if entry is None:
            continue
        m = entry["metricas"]
        lines.append(
            f"| {MODEL_NAMES.get(model, model)} | {entry['semillas']} | {entry['n']} | "
            f"{_mean_sd(m['f1_macro'])} | {_interval(m['f1_macro']['intervalo'])} | "
            f"{_mean_sd(m['exactitud_balanceada'])} | {_mean_sd(m['exactitud'])} | "
            f"{_mean_sd(m[top_name])} | {_mean_sd(m['mcc'])} |"
        )
    return lines


def _breakdown_lines(by_model: dict[str, Any]) -> list[str]:
    models = [m for m in _models(by_model) if "algoritmo" in by_model[m]]
    first = by_model[models[0]]["algoritmo"]["desgloses"]
    lines: list[str] = []
    for name, entries in first.items():
        lines += [
            "",
            f"Desglose por `{name}` (F1 macro, media ± desviación):",
            "",
            "| Valor | n | " + " | ".join(MODEL_NAMES.get(m, m) for m in models) + " |",
            "|---|---|" + "---|" * len(models),
        ]
        for index, entry in enumerate(entries):
            cells = []
            for model in models:
                rows = by_model[model]["algoritmo"]["desgloses"].get(name, [])
                cells.append(_mean_sd(rows[index]["f1_macro"]) if index < len(rows) else "—")
            lines.append(f"| {entry['valor']} | {entry['n']} | " + " | ".join(cells) + " |")
    return lines


def _unknown_lines(unknowns: dict[str, Any]) -> list[str]:
    counts = unknowns["circuitos"]
    by_algorithm = ", ".join(f"`{k}` {v}" for k, v in counts["desconocidos_por_algoritmo"].items())
    lines = [
        "",
        "## Desconocidos (`abierto`, sec. 6)",
        "",
        f"- Conocidos evaluados: {counts['conocidos']}; desconocidos: **{counts['desconocidos']}** "
        f"({by_algorithm}); con variantes `solo_evaluacion`: "
        f"{counts['desconocidos_con_variantes']}; circuitos −1: {counts['solo_familia']}.",
        f"- Detector por semilla con el train de `abierto` ({counts['train_detector']} circuitos) "
        f"y umbral sobre {counts['conocidos_val_umbral']} conocidos de val; los umbrales son los "
        "de la fase 16 (el reajuste los reproduce dentro de la tolerancia).",
        f"- Cifras: media ± desviación ({unknowns['semillas']} semillas).",
        "",
        "| Puntuación | AUROC | Falsos aceptados | Conocidos aceptados | F1 «desconocido» (21 "
        "clases) | Rechazo de los −1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in unknowns["por_puntuacion"].items():
        lines.append(
            f"| {SCORE_NAMES.get(name, name)} | {_mean_sd(entry['auroc'])} | "
            f"{_mean_sd(entry['falsos_aceptados'])} | {_mean_sd(entry['aceptados_conocidos'])} | "
            f"{_mean_sd(entry['f1_desconocido'])} | {_mean_sd(entry['rechazo_solo_familia'])} |"
        )
    scores = list(unknowns["por_puntuacion"])
    lines += [
        "",
        "Tasa de detección por algoritmo desconocido (%, media ± desviación; IC 95 % de grupos "
        "y semillas):",
        "",
        "| Algoritmo | Circuitos | " + " | ".join(SCORE_NAMES.get(s, s) for s in scores) + " |",
        "|---|---|" + "---|" * len(scores),
    ]
    first = unknowns["por_puntuacion"][scores[0]]["deteccion_por_algoritmo"]
    for algorithm, entry in first.items():
        cells = []
        for score in scores:
            value = unknowns["por_puntuacion"][score]["deteccion_por_algoritmo"][algorithm]
            cells.append(f"{_mean_sd(value)} ({_interval(value['intervalo'])})")
        lines.append(f"| `{algorithm}` | {entry['circuitos']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Acierto de familia (cabeza de familia, se detecten o no):",
        "",
        "| Algoritmo | Circuitos | Grupos | Acierto (%) | IC 95 % |",
        "|---|---|---|---|---|",
    ]
    for algorithm, entry in unknowns["acierto_familia"].items():
        lines.append(
            f"| `{algorithm}` | {entry['circuitos']} | {entry['grupos']} | {_mean_sd(entry)} | "
            f"{_interval(entry['intervalo'])} |"
        )
    lines += [
        "",
        "Tabla secundaria: los desconocidos con sus variantes `solo_evaluacion` (falsos "
        "aceptados y detección por algoritmo, %):",
        "",
        "| Puntuación | Desconocidos | Falsos aceptados | Detección por algoritmo |",
        "|---|---|---|---|",
    ]
    for name, entry in unknowns["por_puntuacion"].items():
        secondary = entry["secundaria_con_variantes"]
        detection = "; ".join(
            f"`{a}` {_mean_sd(v)}" for a, v in secondary["deteccion_por_algoritmo"].items()
        )
        lines.append(
            f"| {SCORE_NAMES.get(name, name)} | {secondary['desconocidos']} | "
            f"{_mean_sd(secondary['falsos_aceptados'])} | {detection} |"
        )
    clustering = unknowns["agrupacion"]
    lines += [
        "",
        "Agrupación HDBSCAN de los circuitos rechazados por Mahalanobis (vectores blanqueados):",
        "",
        "| Puntos | Grupos | Fracción de ruido (%) | Pureza (%) |",
        "|---|---|---|---|",
        f"| {_plain(clustering['puntos'])} | {_plain(clustering['grupos'])} | "
        f"{_mean_sd(clustering['ruido'])} | {_mean_sd(clustering['pureza'])} |",
        "",
        "Quiénes son los rechazados por Mahalanobis (circuitos, media ± desviación):",
        "",
        "| Desconocidos de verdad | Conocidos rechazados por error | Circuitos −1 |",
        "|---|---|---|",
        "| "
        + " | ".join(
            _plain(unknowns["rechazados_mahalanobis"][k])
            for k in ("desconocidos", "conocidos", "solo_familia")
        )
        + " |",
    ]
    return lines


def _plain(entry: dict[str, Any]) -> str:
    if entry["media"] is None:
        return "—"
    spread = "—" if entry["desviacion"] is None else f"{entry['desviacion']:.1f}"
    return f"{entry['media']:.1f} ± {spread}"


def _execution_lines(execution: dict[str, Any]) -> list[str]:
    launches = execution["lanzamientos"]
    if not execution["continuacion"]:
        return [
            f"- Ejecución `{execution['id']}`: un solo lanzamiento ({launches[0]}), sin reanudar."
        ]
    reused = execution["semillas_explicabilidad_reutilizadas"]
    return [
        f"- **Ejecución `{execution['id']}` reanudada:** {len(launches)} lanzamientos "
        f"({', '.join(launches)}). Los relanzamientos son continuación de la misma ejecución, y "
        "así constan en `results/accesos_test.log` («(continuación)»); las predicciones se "
        "recalculan en cada lanzamiento. Semillas de explicabilidad hechas en un lanzamiento "
        f"anterior y reutilizadas: {', '.join(map(str, reused)) or 'ninguna'}.",
    ]


def render_report(summary: dict[str, Any]) -> str:
    """The whole report (module docstring)."""
    from qcclass.puesta_a_punto.ejecutar import explainability_lines

    rehearsal = summary["modo"] == "ensayo"
    title = (
        "# ENSAYO de la fase 17 sobre val (las cifras no significan nada)"
        if rehearsal
        else "# Fase 17: evaluación final"
    )
    logged = "sí" if summary["accesos_test_registrados"] else "ninguno"
    lines = [title, ""]
    if rehearsal:
        lines += [
            "> Mismo código que la evaluación real, con val en lugar de test y sin pedir nunca "
            "test ni los desconocidos (`results/accesos_test.log` no cambia). Los modelos de "
            "cuatro protocolos se entrenaron con ese val, y los circuitos −1 de val hacen de "
            "desconocidos: solo comprueba que todo se ejecuta de principio a fin.",
            "",
        ]
    lines += [
        f"- Pre-registro: `docs/PLAN_ANALISIS.md`, etiqueta `{summary['etiqueta_preregistro']}` "
        f"(commit `{summary['commit_etiqueta'][:12]}`), idéntico byte a byte.",
        f"- Código: commit `{summary['git_commit'][:12]}`; dataset "
        f"`{summary['version_dataset']}` (huella `{summary['huella_dataset'][:12]}`); "
        f"equipo `{summary['equipo']}`, dispositivo `{summary['dispositivo']}`.",
        f"- Conjunto evaluado: **{summary['conjunto_evaluado']}**; accesos registrados en "
        f"`results/accesos_test.log`: {logged}.",
        f"- Duración de este lanzamiento: {summary['segundos_total'] / 3600:.2f} h.",
        *_execution_lines(summary["ejecucion"]),
        "",
        "Filas evaluadas por protocolo (papel):",
        "",
    ]
    for protocol, roles in summary["filas_por_protocolo"].items():
        lines.append(f"- `{protocol}`: " + ", ".join(f"{k} {v}" for k, v in roles.items()))
    comparisons = summary["comparaciones"]
    lines += [
        "",
        "## Comparaciones principales (familia de Holm, sec. 2.2)",
        "",
        "F1 macro de algoritmo (%). d̂ en puntos; intervalos sin ajustar; un modelo con semillas "
        "promedia sus semillas (D3).",
        "",
        *_comparison_lines(comparisons["principales"], "principales"),
        "",
        "## Hipótesis secundarias (fuera de la familia de Holm, sec. 2.4)",
        "",
        "**Secundarias:** el veredicto estadístico usa el p sin ajustar.",
        "",
        *_comparison_lines(comparisons["secundarias"], "secundarias"),
        "",
        "## Comparaciones exploratorias",
        "",
        "**Exploratorias:** sin Holm ni veredictos.",
        "",
        *_comparison_lines(comparisons["exploratorias"], "exploratorias"),
    ]
    metrics = summary["metricas"]
    top_name = next(
        k
        for k in next(iter(next(iter(metrics["por_protocolo"].values())).values()))["algoritmo"][
            "metricas"
        ]
        if k not in METRICS
    )
    lines += [
        "",
        "## Métricas por protocolo (sec. 3)",
        "",
        "Cabeza de algoritmo, %: media ± desviación entre semillas en el conjunto completo (WL, "
        "determinista: «—»), e IC 95 % de la media (grupos y semillas).",
    ]
    for protocol, by_model in metrics["por_protocolo"].items():
        lines += ["", f"### `{protocol}`", "", *_metric_lines(by_model, "algoritmo", top_name)]
        if any("familia" in e for e in by_model.values()):
            lines += [
                "",
                "Cabeza de familia (exploratoria):",
                "",
                *_metric_lines(by_model, "familia", top_name),
            ]
        if any("solo_evaluacion" in e for e in by_model.values()):
            lines += [
                "",
                "Variantes `solo_evaluacion` con clase (exploratoria):",
                "",
                *_metric_lines(by_model, "solo_evaluacion", top_name),
            ]
        note = (
            " (lectura principal del protocolo: el desglose por nivel)"
            if protocol == "por_nivel"
            else " (exploratorios)"
        )
        lines += ["", f"Desgloses{note}:", *_breakdown_lines(by_model)]
    noise = metrics["ruido_gnn"]
    lines += [
        "",
        "## Ruido de la GNN (contexto, sec. 4)",
        "",
        f"σ combinada de la F1 macro de la GNN: **{_pct(noise['sigma'], 2)} puntos** "
        f"({noise['grados_libertad']} grados de libertad; media de las varianzas entre semillas "
        "de " + ", ".join(f"`{p}`" for p in noise["varianzas"]) + "). No decide ninguna "
        "comparación.",
    ]
    if summary["desconocidos"]:
        lines += _unknown_lines(summary["desconocidos"])
    explain = summary["explicabilidad"]
    ig = explain["gradientes_integrados"]
    block = explain["bloque_caracteristico"]
    lines += [
        "",
        "## Explicabilidad (`aleatorio`, sec. 5 y enmienda 2)",
        "",
        f"- Variantes etiquetadas (F7) con clase: **{explain['variantes']}** (sustituye a 556); "
        f"bien clasificadas por las {len(explain['semillas'])} semillas: "
        f"**{explain['bien_clasificados']}**.",
        f"- Gradientes integrados: {ig['repetidos_con_mas_pasos']} repeticiones con más pasos; "
        f"**{ig['excluidos']} excluidos** ({_pct(ig['fraccion_excluida'])} %).",
        f"- Con bloque característico: **{block['variantes_con_bloque']}** variantes (sustituye "
        f"a 337); sin la etiqueta del bloque: {block['sin_la_etiqueta_por_clase'] or 'ninguna'}.",
    ]
    lines += explainability_lines(
        explain,
        detector_text=(
            "La tabla de la fase 16 (sin modelo, en val de `abierto`), aplicada igual en la fase "
            "17 (enmienda 1): solo los pares válidos entran en la comparación de patrones."
        ),
        heading="###",
        links=f"{EXPLAIN_LINKS}/",
    )
    return "\n".join(lines) + "\n"
