"""Figures the pre-registration (docs/PLAN_ANALISIS.md, phase 14) fixes in advance.

Nothing here reads test predictions or the unknown circuits: only validation predictions
(out-of-fold of the cross-validation of ``aleatorio``), the training split and the sizes of
the test sets (number of groups, a property of the split).

1. ``anchura_equivalencia.{json,md}``: expected width of the interval of the difference
   GNN - WL in macro F1 of the algorithm head, with the algorithm of D3 (independent seeds
   per model, the same groups for both). The groups of the out-of-fold predictions are
   resampled with the size of the test set (m-out-of-n bootstrap), so the width is that
   of a test-sized sample. Used to justify the +/-1 point equivalence margin (D6).
2. ``clases_angulos.csv``: classes whose circuits depend on angles that are not multiples of
   pi/16 (secondary hypothesis H-c), with the rule of the pre-registration applied to the
   training circuits of ``aleatorio``.

Usage: ``.venv/bin/python scripts/preregistro_calculos.py`` (from the repository root).
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from qcclass.config import load_dataset_config, load_evaluation_config, load_experiment_config
from qcclass.entrenamiento.ablaciones import OUTPUT_DIR as ABLATIONS_DIR
from qcclass.entrenamiento.busqueda_gnn import OOF_FILE
from qcclass.entrenamiento.gnn_experimento import OUTPUT_DIR as GNN_DIR
from qcclass.entrenamiento.informe_ablaciones import RUN_PREDICTIONS
from qcclass.evaluacion.bootstrap import group_counts
from qcclass.evaluacion.metricas import scores_from_confusion
from qcclass.evaluacion.predicciones import head_rows
from qcclass.formatos.comun import LabelVocabulary
from qcclass.lineabase.ejecutar import OUTPUT_DIR as BASELINE_DIR
from qcclass.lineabase.estudio import STUDIES_DIR
from qcclass.lineabase.resumen import collect_results, finalists
from qcclass.semillas import derive_seed
from qcclass.versionado import LABEL_VOCABULARY_FILE

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = "preregistro"
HEAD = "algoritmo"
MARGIN = 0.01  # +/-1 point of macro F1 (D6)
CHUNK = 500
ANGLE_STEP = math.pi / 16
TOKEN_ROUNDING = 1e-3  # tokens store angles with 3 decimals (rounding error <= 5e-4 rad)
RUNS_FILE = "ejecuciones.csv"  # written by qcclass informe-ablaciones-gnn
ANGLE_SHARE = 0.5  # H-c: class included if at least this share of its train circuits ...


def _seed_tables(results: Path, ablations: dict) -> dict[int, pd.DataFrame]:
    """Out-of-fold predictions of the complete GNN per seed (5 blocks together)."""
    reference = ablations["referencia"]
    tables = {
        int(reference["semilla"]): pd.read_parquet(
            results / GNN_DIR / reference["experimento_mlflow"] / reference["huella"] / OOF_FILE
        )
    }
    runs = pd.read_csv(results / ABLATIONS_DIR / ablations["nombre"] / RUNS_FILE)
    for seed in ablations["semillas"]["completo_cv"]:
        chosen = runs[
            (runs.variante == "completo") & (runs.protocolo == "aleatorio") & (runs.semilla == seed)
        ]
        if len(chosen) != 5:
            raise ValueError(f"seed {seed}: {len(chosen)} blocks, expected 5")
        tables[int(seed)] = pd.concat(
            [
                pd.read_parquet(
                    results / GNN_DIR / ablations["nombre"] / "mlflow" / r / RUN_PREDICTIONS
                )
                for r in chosen.run_id
            ],
            ignore_index=True,
        )
    return tables


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    return head_rows(table, HEAD).sort_values("id").reset_index(drop=True)


def _f1_per_resample(counts, weights: np.ndarray) -> np.ndarray:
    k = counts.n_classes
    out = []
    for start in range(0, len(weights), CHUNK):
        w = weights[start : start + CHUNK]
        out.append(scores_from_confusion((w @ counts.confusion).reshape(len(w), k, k))["f1_macro"])
    return np.concatenate(out)


def _test_groups(dataset, protocol: str) -> int:
    split = pd.read_csv(dataset.rutas.splits / f"{protocol}.csv")
    meta = pd.read_csv(dataset.rutas.metadata, usecols=["id", "group_id", "clase"])
    test = split[(split.conjunto == "test") & ~split.solo_evaluacion.astype(bool)]
    test = test.merge(meta, on="id")
    return int(test[test.clase.notna()].group_id.nunique())


def expected_width(dataset, evaluation, ablations: dict, seeds: list[int], size: int, key: str):
    """Distribution of the difference GNN - WL with the algorithm of D3 (see the module
    docstring); ``size`` groups per resample."""
    results = dataset.rutas.resultados
    gnn = {s: _rows(t) for s, t in _seed_tables(results, ablations).items() if s in seeds}
    chosen = finalists(collect_results(results / BASELINE_DIR))
    study = chosen[chosen.peldano == "wl"].estudio.iloc[0]
    wl = _rows(pd.read_parquet(results / BASELINE_DIR / STUDIES_DIR / study / RUN_PREDICTIONS))
    for s, t in gnn.items():
        if not (t.id.equals(wl.id) and t[f"y_{HEAD}"].equals(wl[f"y_{HEAD}"])):
            raise ValueError(f"seed {s}: not the same rows or targets as WL")
    vocabulary = LabelVocabulary.from_json(
        json.loads((dataset.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )
    n_classes = len(vocabulary.classes)

    def counts(t: pd.DataFrame):
        return group_counts(t[f"y_{HEAD}"], t[f"pred_{HEAD}"], t["group_id"], n_classes)

    wl_counts = counts(wl)
    gnn_counts = [counts(gnn[s]) for s in seeds]
    n_groups = len(wl_counts.groups)
    rng = np.random.default_rng(derive_seed(evaluation.semilla, "preregistro", "anchura", key))
    resamples = evaluation.bootstrap.remuestreos
    # step 1: the same groups for both models (multinomial counts of `size` draws)
    weights = rng.multinomial(size, np.full(n_groups, 1.0 / n_groups), size=resamples).astype(float)
    # step 2: macro F1 of every seed of every model on every resample
    gnn_f1 = np.stack([_f1_per_resample(c, weights) for c in gnn_counts])  # (seeds, R)
    wl_f1 = _f1_per_resample(wl_counts, weights)  # WL is deterministic: no seed dimension
    # step 3: seeds of the GNN resampled with replacement, independently of the groups
    picks = rng.integers(len(seeds), size=(resamples, len(seeds)))
    gnn_mean = gnn_f1[picks, np.arange(resamples)[:, None]].mean(axis=1)
    # step 4: difference of the means
    diff = gnn_mean - wl_f1
    ones = np.ones((1, n_groups))
    point = float(
        np.mean([_f1_per_resample(c, ones)[0] for c in gnn_counts])
        - _f1_per_resample(wl_counts, ones)[0]
    )
    se = float(diff.std(ddof=1))
    q = np.percentile(diff, [2.5, 5, 95, 97.5])

    def p_equivalence(delta: float) -> float:
        # normal approximation: the 90 % interval d +/- 1.645 se lies within +/-MARGIN
        room = MARGIN - norm.ppf(0.95) * se
        if room <= 0:
            return 0.0
        return float(norm.cdf((room - delta) / se) - norm.cdf((-room - delta) / se))

    return {
        "semillas_gnn": seeds,
        "grupos_por_remuestreo": size,
        "grupos_fuera_de_bloque": n_groups,
        "circuitos_fuera_de_bloque": len(wl),
        "diferencia_fuera_de_bloque": point,
        "error_tipico": se,
        "anchura_ic95": float(q[3] - q[0]),
        "anchura_ic90": float(q[2] - q[1]),
        "semi_anchura_ic90": float((q[2] - q[1]) / 2),
        "p_equivalencia_si_diferencia_0": p_equivalence(0.0),
        "p_equivalencia_si_diferencia_fuera_de_bloque": p_equivalence(point),
        "margen_minimo_80_si_diferencia_0": float((norm.ppf(0.95) + norm.ppf(0.9)) * se),
    }


def angle_classes(dataset) -> pd.DataFrame:
    """Share of the training circuits of every class (``aleatorio``, all levels, without
    evaluation-only variants) with at least one angle that is not a multiple of pi/16."""
    split = pd.read_csv(dataset.rutas.splits / "aleatorio.csv")
    meta = pd.read_csv(dataset.rutas.metadata, usecols=["id", "clase", "nivel"])
    train = split[(split.conjunto == "train") & ~split.solo_evaluacion.astype(bool)]
    train = train.merge(meta, on="id")
    train = train[train.clase.notna()]
    wanted = set(train.id)
    off: dict[str, bool] = {}
    with open(dataset.rutas.tokens / "tokens.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] not in wanted:
                continue
            found = False
            for token in row["tokens"]:
                for part in token.split()[1:]:
                    if part.startswith("q"):
                        continue
                    k = float(part) / ANGLE_STEP
                    if abs(k - round(k)) * ANGLE_STEP > TOKEN_ROUNDING:
                        found = True
                        break
                if found:
                    break
            off[row["id"]] = found
    train["angulo_no_multiplo"] = train.id.map(off)
    if train.angulo_no_multiplo.isna().any():
        raise ValueError("train circuits without tokens")
    table = (
        train.groupby("clase")
        .agg(circuitos=("id", "size"), con_angulo_no_multiplo=("angulo_no_multiplo", "sum"))
        .reset_index()
    )
    table["proporcion"] = table.con_angulo_no_multiplo / table.circuitos
    table["incluida"] = table.proporcion >= ANGLE_SHARE
    return table.sort_values(["incluida", "proporcion", "clase"], ascending=[False, False, True])


def main() -> None:
    dataset = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    evaluation = load_evaluation_config(ROOT / "configs" / "evaluacion.yaml")
    ablations = load_experiment_config(
        ROOT / "configs" / "experimentos" / "gnn_ablaciones.yaml", ["nombre", "referencia"]
    )
    output = dataset.rutas.resultados / OUTPUT
    output.mkdir(parents=True, exist_ok=True)

    sizes = {p: _test_groups(dataset, p) for p in ("aleatorio", "por_tamano")}
    fresh = [int(s) for s in ablations["semillas"]["completo_cv"]]
    every = [int(ablations["referencia"]["semilla"]), *fresh]
    cases = {
        f"{protocol}_semillas_{'_'.join(map(str, seeds))}": expected_width(
            dataset, evaluation, ablations, seeds, size, f"{protocol}_{seeds}"
        )
        for protocol, size in sizes.items()
        for seeds in (fresh, every)
    }
    payload = {
        "exploratorio": False,
        "uso": "Justificación del margen de equivalencia (D6) de docs/PLAN_ANALISIS.md",
        "margen": MARGIN,
        "grupos_de_test_con_clase_de_algoritmo": sizes,
        "casos": cases,
    }
    (output / "anchura_equivalencia.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Anchura esperada del intervalo GNN − WL (pre-registro, D6)",
        "",
        "Predicciones fuera de bloque de la validación cruzada de `aleatorio` (sin test). "
        "Algoritmo de D3: los mismos grupos para los dos modelos, remuestreados con el tamaño "
        "del test del protocolo; semillas de la GNN remuestreadas aparte; WL determinista. "
        f"{evaluation.bootstrap.remuestreos} remuestreos. Puntos de F1 macro de algoritmo.",
        "",
        "| Caso | Grupos por remuestreo | Diferencia fuera de bloque | Error típico | "
        "Anchura IC 95 % | Anchura IC 90 % | P(equivalencia) si Δ = 0 | "
        "P(equivalencia) si Δ = la de validación | Margen con 80 % si Δ = 0 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in cases.items():
        lines.append(
            f"| {name} | {c['grupos_por_remuestreo']}"
            f" | {100 * c['diferencia_fuera_de_bloque']:+.2f}"
            f" | {100 * c['error_tipico']:.2f} | {100 * c['anchura_ic95']:.2f}"
            f" | {100 * c['anchura_ic90']:.2f} | {c['p_equivalencia_si_diferencia_0']:.2f}"
            f" | {c['p_equivalencia_si_diferencia_fuera_de_bloque']:.2f}"
            f" | ±{100 * c['margen_minimo_80_si_diferencia_0']:.2f} |"
        )
    (output / "anchura_equivalencia.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    angle_classes(dataset).to_csv(output / "clases_angulos.csv", index=False)
    print((output / "anchura_equivalencia.md").read_text(encoding="utf-8"))
    print(pd.read_csv(output / "clases_angulos.csv").to_string(index=False))


if __name__ == "__main__":
    main()
