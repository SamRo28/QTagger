"""Ablations of the GNN (phase 13, ``qcclass ablaciones-gnn``) and the reading rule.

Configuration: ``configs/experimentos/gnn_ablaciones.yaml``. Every variant is the best
configuration (``base``, the phase 12 result) with a few settings changed and nothing
retuned. The work, in this order (every run resumes; a finished run is not trained again):

1. **Complete model in the cross-validation**: seed 1 of every block is the search trial
   (``referencia``, never retrained); ``semillas.completo_cv`` adds the other seeds.
2. **Every ablation in the cross-validation** with ``semillas.ablacion_cv`` (one seed).
3. **Rule** (:func:`read_ablation`, fixed before any result, ``PLAN_Modelos.md``, phase 13):
   σ = within-block standard deviation of the complete model over its seeds, pooled over the
   blocks; Δ = mean over the blocks of (ablation − mean of the complete seeds);
   SD(Δ) = σ·√((1/n_ablation + 1/n_complete) / blocks). ``|Δ| < umbral_ruido·SD``:
   indistinguishable from the training noise; ``|Δ| ≥ umbral_efecto·SD``: effect; in
   between: doubtful.
4. **Doubtful ablations** get ``semillas.dudosa_cv`` in every block and are read again with
   the mean of their seeds (the result is reported as it is, no third round).
5. **Fixed protocol** (``protocolo_fijo``, ``por_tamano``): the complete model and every
   ablation with ``semillas.por_tamano``, trained on train and evaluated on val. There σ_pt
   is the pooled standard deviation of the seeds of all its variants and SD(Δ) =
   σ_pt·√(2/n) (no extra round).

Seeds are shared between variants (the complete model and the ablations use the same ones),
which pairs the comparisons; the formula of SD(Δ) treats them as independent, so it is
conservative. The F1 of every run is the macro F1 of the algorithm head on its held-out
part (evaluation-only variants out), as in the search.

``--prueba`` trains every variant for ``prueba.epocas`` epochs on block 0 and on the fixed
protocol (own MLflow experiment) and writes the measured times and the estimate of the whole
phase to ``<resultados>/ablaciones/<nombre>/prueba_tiempos.csv``.
"""

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qcclass.circuitos import write_text_atomic
from qcclass.config import ConfigError, load_experiment_config
from qcclass.data.particiones import CV_PROTOCOL
from qcclass.entrenamiento.gnn import TrainingSettings, complete_model_settings
from qcclass.entrenamiento.gnn_experimento import GNNExperiment, load_gnn_experiment

logger = logging.getLogger(__name__)

OUTPUT_DIR = "ablaciones"
COMPLETE = "completo"
STATE_FILE = "regla_validacion_cruzada.json"
TEST_TIMES_FILE = "prueba_tiempos.csv"
REQUIRED = (
    "nombre",
    "experimento_mlflow",
    "base",
    "referencia",
    "semillas",
    "protocolo_fijo",
    "variantes",
    "regla",
)
NOISE = "indistinguible del ruido de entrenamiento"
EFFECT = "efecto"
DOUBTFUL = "dudosa"
VARIANT_TAG = "variante"


@dataclass(frozen=True)
class Variant:
    """One model of the phase: the complete one or an ablation."""

    name: str
    model: dict[str, Any]
    training: TrainingSettings

    @property
    def family_interpretable(self) -> bool:
        """Without the family loss (λ = 0) the family head does not learn."""
        return self.training.lambda_familia > 0


@dataclass(frozen=True)
class AblationConfig:
    """Parsed ``gnn_ablaciones.yaml``."""

    name: str
    mlflow_experiment: str
    base: GNNExperiment
    reference: dict[str, Any]
    complete_seeds: tuple[int, ...]
    ablation_seeds: tuple[int, ...]
    doubtful_seeds: tuple[int, ...]
    fixed_seeds: tuple[int, ...]
    fixed_protocol: str
    variants: dict[str, Variant]
    noise_threshold: float
    effect_threshold: float
    test_epochs: int
    raw: dict[str, Any]

    @property
    def models(self) -> dict[str, Variant]:
        """The complete model and every ablation, in that order."""
        complete = Variant(COMPLETE, self.base.model, self.base.training)
        return {COMPLETE: complete, **self.variants}

    def experiment(self, variant: str, *, test: bool = False) -> GNNExperiment:
        """GNN experiment of one variant (own result folder; one MLflow experiment)."""
        model = self.models[variant]
        suffix = "_prueba" if test else ""
        return replace(
            self.base,
            name=f"{self.name}_{variant}{suffix}",
            mlflow_experiment=f"{self.mlflow_experiment}{suffix}",
            model=model.model,
            training=model.training,
        )


def _seeds(data: dict[str, Any], key: str) -> tuple[int, ...]:
    values = tuple(int(s) for s in data.get(key) or ())
    if len(set(values)) != len(values):
        raise ValueError(f"semillas.{key} repeats a seed")
    return values


def load_ablation_config(path: Path | str) -> AblationConfig:
    """Load the phase 13 configuration.

    Raises:
        ConfigError: if a key is missing or a value is invalid.
    """
    data = load_experiment_config(path, REQUIRED)
    try:
        base = load_gnn_experiment(Path(data["base"]))
        variants = {}
        for name, changes in dict(data["variantes"]).items():
            if name == COMPLETE:
                raise ValueError(f"'{COMPLETE}' is the base, not an ablation")
            changes = dict(changes or {})
            if unknown := sorted(set(changes) - {"modelo", "entrenamiento"}):
                raise ValueError(f"variant {name}: unknown sections {unknown}")
            model = complete_model_settings({**base.model, **(changes.get("modelo") or {})})
            training = TrainingSettings.from_mapping(
                {**base.training.as_dict(), **(changes.get("entrenamiento") or {})}
            )
            if model == complete_model_settings(base.model) and training == base.training:
                raise ValueError(f"variant {name} changes nothing")
            variants[name] = Variant(name, model, training)
        seeds = dict(data["semillas"])
        reference = dict(data["referencia"])
        if int(reference["semilla"]) != base.seed:
            raise ValueError("referencia.semilla must be the seed of the base experiment")
        rule = dict(data["regla"])
        config = AblationConfig(
            name=str(data["nombre"]),
            mlflow_experiment=str(data["experimento_mlflow"]),
            base=base,
            reference=reference,
            complete_seeds=_seeds(seeds, "completo_cv"),
            ablation_seeds=_seeds(seeds, "ablacion_cv"),
            doubtful_seeds=_seeds(seeds, "dudosa_cv"),
            fixed_seeds=_seeds(seeds, "por_tamano"),
            fixed_protocol=str(data["protocolo_fijo"]),
            variants=variants,
            noise_threshold=float(rule["umbral_ruido"]),
            effect_threshold=float(rule["umbral_efecto"]),
            test_epochs=int((data.get("prueba") or {}).get("epocas", 2)),
            raw=data,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{Path(path).name}: {exc}") from exc
    if base.seed in config.complete_seeds:
        raise ConfigError("semillas.completo_cv must not repeat the seed of the reference")
    if not 0 < config.noise_threshold < config.effect_threshold:
        raise ConfigError("regla: 0 < umbral_ruido < umbral_efecto")
    if config.fixed_protocol == CV_PROTOCOL:
        raise ConfigError(f"protocolo_fijo must not be {CV_PROTOCOL}")
    return config


# --------------------------------------------------------------------------------------------
# Rule
# --------------------------------------------------------------------------------------------


def pooled_sd(groups: list[list[float]]) -> tuple[float, int]:
    """Pooled standard deviation of several groups (mean of their variances with n − 1,
    weighted by their degrees of freedom) and its degrees of freedom."""
    usable = [np.asarray(g, dtype=float) for g in groups if len(g) > 1]
    freedom = sum(len(g) - 1 for g in usable)
    if not freedom:
        return float("nan"), 0
    squares = sum(float(((g - g.mean()) ** 2).sum()) for g in usable)
    return math.sqrt(squares / freedom), freedom


def delta_sd(sigma: float, n_ablation: int, n_complete: int, blocks: int) -> float:
    """SD(Δ) = σ·√((1/n_ablation + 1/n_complete) / blocks)."""
    return sigma * math.sqrt((1 / n_ablation + 1 / n_complete) / blocks)


def reading(delta: float, sd: float, noise: float, effect: float) -> str:
    """Reading of a difference: noise, effect or doubtful (see the module docstring)."""
    ratio = abs(delta) / sd
    if ratio < noise:
        return NOISE
    return EFFECT if ratio >= effect else DOUBTFUL


def read_ablation(
    ablation: dict[int, list[float]],
    complete: dict[int, list[float]],
    sigma: float,
    noise: float,
    effect: float,
) -> dict[str, Any]:
    """Δ, SD(Δ), |Δ|/SD and reading of one ablation; ``{block: [F1 of every seed]}``.

    Raises:
        ValueError: if the two models do not cover the same blocks or a block has a different
            number of seeds than the others.
    """
    if set(ablation) != set(complete):
        raise ValueError(f"blocks differ: {sorted(ablation)} and {sorted(complete)}")
    n_ablation = {len(v) for v in ablation.values()}
    n_complete = {len(v) for v in complete.values()}
    if len(n_ablation) != 1 or len(n_complete) != 1:
        raise ValueError("every block needs the same number of seeds")
    blocks = sorted(ablation)
    differences = [float(np.mean(ablation[b]) - np.mean(complete[b])) for b in blocks]
    delta = float(np.mean(differences))
    sd = delta_sd(sigma, n_ablation.pop(), n_complete.pop(), len(blocks))
    return {
        "delta": delta,
        "sd_delta": sd,
        "razon": abs(delta) / sd,
        "lectura": reading(delta, sd, noise, effect),
        "semillas": len(ablation[blocks[0]]),
        "diferencias_por_bloque": dict(zip(blocks, differences, strict=True)),
    }


# --------------------------------------------------------------------------------------------
# Work list
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """One training run of the phase."""

    variant: str
    protocol: str
    block: int
    seed: int


def cv_jobs(config: AblationConfig, blocks: int) -> list[Job]:
    """Steps 1 and 2: extra seeds of the complete model, then every ablation."""
    jobs = [
        Job(COMPLETE, CV_PROTOCOL, block, seed)
        for seed in config.complete_seeds
        for block in range(blocks)
    ]
    jobs += [
        Job(name, CV_PROTOCOL, block, seed)
        for name in config.variants
        for seed in config.ablation_seeds
        for block in range(blocks)
    ]
    return jobs


def doubtful_jobs(config: AblationConfig, variants: list[str], blocks: int) -> list[Job]:
    """Step 4: the extra seeds of the doubtful ablations."""
    return [
        Job(name, CV_PROTOCOL, block, seed)
        for name in variants
        for seed in config.doubtful_seeds
        for block in range(blocks)
    ]


def fixed_jobs(config: AblationConfig) -> list[Job]:
    """Step 5: every model with every seed on the fixed protocol."""
    return [
        Job(name, config.fixed_protocol, 0, seed)
        for name in config.models
        for seed in config.fixed_seeds
    ]


def cv_reading(
    config: AblationConfig, f1: dict[tuple[str, int, int], float], blocks: int
) -> dict[str, Any]:
    """σ of the complete model and the reading of every ablation in the cross-validation;
    ``f1``: ``{(variant, block, seed): macro F1}`` (the reference included as seed
    ``base.seed`` of the complete model)."""

    def by_block(variant: str) -> dict[int, list[float]]:
        found = {}
        for block in range(blocks):
            values = [v for (name, b, _), v in sorted(f1.items()) if name == variant and b == block]
            if values:
                found[block] = values
        return found

    complete = by_block(COMPLETE)
    sigma, freedom = pooled_sd(list(complete.values()))
    result: dict[str, Any] = {
        "sigma": sigma,
        "grados_libertad": freedom,
        "semillas_completo": len(next(iter(complete.values()), [])),
        "umbral_ruido": config.noise_threshold,
        "umbral_efecto": config.effect_threshold,
        "ablaciones": {},
    }
    for name in config.variants:
        ablation = by_block(name)
        if len(ablation) != blocks:
            continue
        seeds = {len(v) for v in ablation.values()}
        if len(seeds) != 1:  # extra seeds of a doubtful ablation not finished yet
            continue
        result["ablaciones"][name] = read_ablation(
            ablation, complete, sigma, config.noise_threshold, config.effect_threshold
        )
    return result


# --------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------

TrainFn = Callable[..., Any]


def _train(train: TrainFn, config: AblationConfig, job: Job, *, test: bool = False, **kwargs):
    experiment = config.experiment(job.variant, test=test)
    training = experiment.training
    if test:
        training = replace(training, epocas=config.test_epochs, evaluar_cada=1)
    logger.info(
        "%s: %s, %s, block %d, seed %d", config.name, job.variant, job.protocol, job.block, job.seed
    )
    return train(
        experiment=experiment,
        block=job.block,
        protocol=job.protocol,
        seed=job.seed,
        training=training,
        tags={VARIANT_TAG: job.variant, "fase": "13"},
        **kwargs,
    )


def reference_f1(client: Any, config: AblationConfig, blocks: int) -> dict[int, float]:
    """Macro F1 of the algorithm head of the reference trial in every block (MLflow).

    Raises:
        ValueError: if the run is missing or a block has no F1.
    """
    from qcclass.entrenamiento.informe_busqueda import runs_by_fingerprint

    runs = runs_by_fingerprint(client, config.reference["experimento_mlflow"])
    run = runs.get(config.reference["huella"])
    if run is None:
        raise ValueError(f"no MLflow run with huella {config.reference['huella']}")
    found = {}
    for block in range(blocks):
        history = client.get_metric_history(run.info.run_id, f"bloque{block}.f1_macro_algoritmo")
        if not history:
            raise ValueError(f"reference run without the F1 of block {block}")
        found[block] = max(history, key=lambda m: m.step).value
    return found


def run_ablations(
    config: AblationConfig,
    train: TrainFn,
    reference: dict[int, float],
    output: Path,
    *,
    blocks: int,
) -> dict[str, Any]:
    """Steps 1 to 5 (see the module docstring); ``train(experiment=..., block=...,
    protocol=..., seed=..., training=..., tags=...)`` returns a result with
    ``f1_macro_algoritmo``. Writes the reading of the cross-validation to
    ``output/regla_validacion_cruzada.json`` after steps 2 and 4."""
    f1 = {(COMPLETE, b, config.base.seed): v for b, v in reference.items()}

    def run_all(jobs: list[Job]) -> None:
        for job in jobs:
            result = _train(train, config, job)
            f1[(job.variant, job.block, job.seed)] = float(result.f1_macro_algoritmo)

    def save(stage: str) -> dict[str, Any]:
        state = {"etapa": stage, **cv_reading(config, f1, blocks)}
        output.mkdir(parents=True, exist_ok=True)
        write_text_atomic(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n", output / STATE_FILE
        )
        return state

    run_all(cv_jobs(config, blocks))
    state = save("validacion_cruzada")
    doubtful = [n for n, r in state["ablaciones"].items() if r["lectura"] == DOUBTFUL]
    if doubtful:
        logger.info("doubtful ablations, extra seeds: %s", ", ".join(doubtful))
        run_all(doubtful_jobs(config, doubtful, blocks))
        state = save("dudosas")
    run_all(fixed_jobs(config))
    return state


def probe_jobs(config: AblationConfig) -> list[Job]:
    """One short run of every model on block 0 and on the fixed protocol."""
    seed = config.base.seed
    return [
        Job(name, protocol, 0, seed)
        for name in config.models
        for protocol in (CV_PROTOCOL, config.fixed_protocol)
    ]


def estimate_hours(
    config: AblationConfig, times: pd.DataFrame, blocks: int, doubtful: int = 0
) -> pd.DataFrame:
    """Predicted hours of every model and protocol from the short runs: ``epocas`` training
    epochs plus one evaluation every ``evaluar_cada`` epochs, times the runs of the phase
    (``doubtful``: ablations that would need the extra seeds, not included by default)."""
    rows = []
    jobs = cv_jobs(config, blocks) + fixed_jobs(config)
    for row in times.to_dict("records"):
        training = config.models[row["variante"]].training
        evaluations = math.ceil(training.epocas / training.evaluar_cada)
        seconds = (
            training.epocas * row["segundos_entrenamiento_epoca"]
            + evaluations * row["segundos_evaluacion"]
        )
        count = sum(
            1 for j in jobs if j.variant == row["variante"] and j.protocol == row["protocolo"]
        )
        rows.append(
            {
                **row,
                "minutos_por_ejecucion": seconds / 60,
                "ejecuciones": count,
                "horas": count * seconds / 3600,
            }
        )
    table = pd.DataFrame(rows)
    if doubtful:
        extra = table[(table["protocolo"] == CV_PROTOCOL) & (table["variante"] != COMPLETE)]
        per = extra["minutos_por_ejecucion"].mean() * len(config.doubtful_seeds) * blocks / 60
        table.attrs["horas_por_dudosa"] = per
    return table


def run_probe(config: AblationConfig, train: TrainFn, output: Path, blocks: int) -> pd.DataFrame:
    """Short runs (``--prueba``) and the time estimate; writes ``prueba_tiempos.csv``."""
    rows = []
    for job in probe_jobs(config):
        result = _train(train, config, job, test=True)
        last = result.history[-1]
        rows.append(
            {
                "variante": job.variant,
                "protocolo": job.protocol,
                "segundos_entrenamiento_epoca": last["segundos_entrenamiento"],
                "segundos_evaluacion": last.get("segundos_evaluacion", 0.0),
                "memoria_gpu_mb": max(h.get("memoria_gpu_mb", 0.0) for h in result.history),
                "microlote_nodos": last.get("microlote_nodos"),
                "f1_prueba": result.f1_macro_algoritmo,
            }
        )
    table = estimate_hours(config, pd.DataFrame(rows), blocks, doubtful=1)
    output.mkdir(parents=True, exist_ok=True)
    write_text_atomic(table.to_csv(index=False), output / TEST_TIMES_FILE)
    return table


__all__ = [
    "COMPLETE",
    "DOUBTFUL",
    "EFFECT",
    "NOISE",
    "OUTPUT_DIR",
    "AblationConfig",
    "Job",
    "cv_jobs",
    "cv_reading",
    "delta_sd",
    "doubtful_jobs",
    "estimate_hours",
    "fixed_jobs",
    "load_ablation_config",
    "pooled_sd",
    "read_ablation",
    "reading",
    "reference_f1",
    "run_ablations",
    "run_probe",
    "probe_jobs",
]
