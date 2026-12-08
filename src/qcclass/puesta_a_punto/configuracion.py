"""Settings of the phase 16 (``configs/experimentos/puesta_a_punto.yaml``).

Every value is fixed by the pre-registration (``docs/PLAN_ANALISIS.md``); the file only
writes them down so that no number lives in the code.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qcclass.config import ConfigError, load_experiment_config

REQUIRED = (
    "nombre",
    "experimento_mlflow",
    "protocolo",
    "semillas",
    "gradientes_integrados",
    "gnnexplainer",
    "bloques_caracteristicos",
    "importantes",
    "motivos",
    "patrones",
    "desconocidos",
)
PATTERNS = ("US", "CE", "AE", "QPE", "UNC", "BE", "AMP")  # sec. 5.2 (PSM excluded)


@dataclass(frozen=True)
class IGSettings:
    """Integrated gradients (sec. 5.3, D2)."""

    steps: int
    retry_steps: int
    relative_error: float
    absolute_error: float
    max_excluded: float


@dataclass(frozen=True)
class ExplainerSettings:
    """GNNExplainer (sec. 5.3)."""

    seeds: tuple[int, ...]
    epochs: int
    learning_rate: float


@dataclass(frozen=True)
class TuningConfig:
    """Contents of ``puesta_a_punto.yaml``."""

    name: str
    mlflow_experiment: str
    protocol: str
    seeds: tuple[int, ...]
    ig: IGSettings
    explainer: ExplainerSettings
    blocks: dict[str, tuple[str, ...]]
    important_fraction: float
    important_minimum: int
    wl_iterations: int
    angle_bins: int
    motifs_per_class: int
    motif_min_gates: int
    signature_fraction: float
    expected_main: dict[str, tuple[str, ...]]
    expected_own: dict[str, tuple[str, ...]]
    detector_minimum: float
    source_contradictions: dict[str, tuple[str, ...]]
    acceptance: float

    def expected(self, level: str) -> dict[str, tuple[str, ...]]:
        """Expected patterns of the ``principal`` level or of the ``secundario`` one (the
        main classes plus the own assignments)."""
        if level == "principal":
            return dict(self.expected_main)
        return {**self.expected_main, **self.expected_own}


def _patterns(values: dict[str, Any], ctx: str) -> dict[str, tuple[str, ...]]:
    result = {}
    for name, patterns in dict(values).items():
        patterns = tuple(str(p) for p in patterns)
        if unknown := sorted(set(patterns) - set(PATTERNS)):
            raise ValueError(f"{ctx}.{name}: unknown patterns {unknown}")
        result[str(name)] = patterns
    return result


def load_tuning_config(path: Path | str) -> TuningConfig:
    """Load the phase 16 configuration.

    Raises:
        ConfigError: if a key is missing or a value is invalid.
    """
    data = load_experiment_config(path, REQUIRED)
    try:
        ig, explainer = dict(data["gradientes_integrados"]), dict(data["gnnexplainer"])
        important, motifs = dict(data["importantes"]), dict(data["motivos"])
        patterns = dict(data["patrones"])
        seeds = tuple(int(s) for s in data["semillas"])
        config = TuningConfig(
            name=str(data["nombre"]),
            mlflow_experiment=str(data["experimento_mlflow"]),
            protocol=str(data["protocolo"]),
            seeds=seeds,
            ig=IGSettings(
                steps=int(ig["pasos"]),
                retry_steps=int(ig["pasos_reintento"]),
                relative_error=float(ig["error_relativo"]),
                absolute_error=float(ig["error_absoluto"]),
                max_excluded=float(ig["max_excluidos"]),
            ),
            explainer=ExplainerSettings(
                seeds=tuple(int(s) for s in explainer["semillas"]),
                epochs=int(explainer["epocas"]),
                learning_rate=float(explainer["tasa_aprendizaje"]),
            ),
            blocks={
                str(k): tuple(str(v) for v in values)
                for k, values in dict(data["bloques_caracteristicos"]).items()
            },
            important_fraction=float(important["fraccion"]),
            important_minimum=int(important["minimo"]),
            wl_iterations=int(motifs["iteraciones_wl"]),
            angle_bins=int(motifs["intervalos_angulo"]),
            motifs_per_class=int(motifs["por_clase"]),
            motif_min_gates=int(motifs["min_puertas"]),
            signature_fraction=float(patterns["fraccion_firma"]),
            expected_main=_patterns(patterns["principales"], "patrones.principales"),
            expected_own=_patterns(patterns["propias"], "patrones.propias"),
            detector_minimum=float(patterns["minimo_detector"]),
            source_contradictions=_patterns(
                patterns["contradicciones_fuente"], "patrones.contradicciones_fuente"
            ),
            acceptance=float(dict(data["desconocidos"])["aceptacion"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{Path(path).name}: {exc}") from exc
    if not set(config.explainer.seeds) <= set(seeds):
        raise ConfigError(f"{Path(path).name}: gnnexplainer.semillas must be among semillas")
    if config.ig.retry_steps <= config.ig.steps:
        raise ConfigError(f"{Path(path).name}: pasos_reintento must exceed pasos")
    if not 0 < config.acceptance < 1:
        raise ConfigError(f"{Path(path).name}: desconocidos.aceptacion must be in (0, 1)")
    return config
