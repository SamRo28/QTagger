# qcclass — quantum circuit classification by algorithm

Goal: train a graph neural network that, given a quantum circuit **flattened to basic gates**
(`rz`, `sx`, `x`, `cx`), identifies which algorithm it implements (Grover, QFT, QAOA,
Deutsch-Jozsa, ...).

This first stage of the repository covers the project structure and the **generation of the
dataset** in all its formats:

| Format | Content | Location |
|---|---|---|
| F1 | Raw OpenQASM 3 circuits from MQT Bench and in-house oracles | `data/raw/` |
| F2 | Flattened, normalised, deduplicated circuits | `data/canonical/` |
| F3 | Global feature vector per circuit | `data/features/` |
| F4 | Gate dependency DAG (PyTorch Geometric) | `data/graphs/dag/` |
| F5 | Qubit interaction graph (PyTorch Geometric) | `data/graphs/cubits/` |
| F6 | Gate token sequences | `data/tokens/` |
| F7 | Per-gate block labels | `data/gate_labels/` |

## Installation

Requires Python 3.13.

```bash
make install    # creates .venv and runs: pip install -c requirements.lock -e ".[dev]"
source .venv/bin/activate
```

`requirements.lock` pins every dependency version; regenerate it with `make lock` after changing
dependencies in `pyproject.toml`.

### Linux / WSL2 with an NVIDIA GPU

No separate lock is needed: on Linux x86_64 the pinned `torch==2.15.0` wheel from PyPI is the
CUDA 13.2 build, and it pins its own `nvidia-*` / `cuda-toolkit` dependencies. CUDA 13
requires an NVIDIA driver **580 or newer**. On WSL2 the driver is the Windows one: update it
on Windows and do not install any NVIDIA driver inside Linux.

```bash
nvidia-smi                       # inside WSL2: driver >= 580, "CUDA Version: 13.x"
# Python 3.13 (any distribution) with uv; or apt install python3.13 python3.13-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.13
# keep the repository and the data on the Linux file system (~/), not on /mnt/c: reading
# thousands of small graph files through /mnt/c is much slower
git clone git@github.com:SamRo28/QTagger.git ~/QTagger && cd ~/QTagger
make install PYTHON_BOOTSTRAP="$(uv python find 3.13)"
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The dataset is not in git. Copy it from the machine that generated it instead of
regenerating it (floating-point differences between platforms could change the files and
therefore the fingerprint):

```bash
# on the machine with the data
COPYFILE_DISABLE=1 tar czf data.tgz data/metadata.csv data/splits data/graphs/dag data/graphs/etiquetas.json
# on the target machine, in the repository root
tar xzf data.tgz && qcclass verificar
```

## Regenerating the dataset

The whole dataset is generated from the `mqt.bench` package and the configuration in `configs/`;
nothing is downloaded and there are no manual steps.

```bash
make dataset        # runs: qcclass todo (generar -> ... -> calidad)
make dataset-mini   # same pipeline on configs/dataset_mini.yaml (4 algorithms, 3-8 qubits),
                    # written to data_mini/ and results_mini/
```

Reports are written to `results/`: `informe_deduplicacion.md`, `informe_particiones.md` and
`informe_dataset.md` (quality report with a coherence check between `metadata.csv` and the
files on disk). Decisions that refine `PLAN.md` are logged in `docs/DECISIONES.md`.

Individual steps are available as subcommands (`qcclass --help`): `generar`, `oraculos`,
`normalizar`, `deduplicar`, `formatos`, `particiones`, `calidad`, `versionar`, `verificar`, `ping`, `servidores`.

`make clean-data` deletes every generated file under `data/`.

The dataset version is recorded in `data/VERSION.json` (git tag `dataset-v1`), together with
the Qiskit and MQT Bench versions that generated it, and checked with
`qcclass versionar --comprobar`; every experiment compares the fingerprints when it starts. Test sets can only be read with `--evaluar-test`; every
access is logged in `results/accesos_test.log`.

## Measuring training cost

`qcclass medir` trains a reference GNN (GINEConv, `src/qcclass/modelos/referencia.py`) on the
train set of the `aleatorio` protocol only, with batches limited by a node budget, and writes
`results/medicion/<machine>_<device>[_amp].json` (machine description, worst-case pass, per
epoch timings, throughput, loss, memory, temperature and a projection of training and Optuna
hours). `results/medicion/` is versioned in git.

```bash
qcclass verificar                                    # data fingerprints vs data/VERSION.json
qcclass medir --dispositivo mps --equipo m3pro       # --amp, --barrido, --max-lotes, --num-workers...
qcclass medir --resumen                              # results/medicion/RESUMEN.md
```

`notebooks/medicion_colab.ipynb` runs the measurement on a Google Colab T4 (required, plain and
with `--amp`); it falls back to torch 2.14.1 + CUDA 12.6 if Colab's driver is older than 580.

## Experiment infrastructure

Machines, servers and per-machine settings are described in `docs/EQUIPOS.md` (Spanish).
MLflow and a shared Optuna storage run on one machine (`make servidores`); every other
machine sets `QCCLASS_MLFLOW_URI` and `QCCLASS_OPTUNA_STORAGE` in an unversioned `.env`
(template: `.env.example`) and checks them with `qcclass ping`. The common evaluation module
(`src/qcclass/evaluacion/`) computes the metrics, breakdowns and group-bootstrap intervals
used by every model.

## Baseline (phase 10)

`qcclass linea-base` runs one Optuna study per feature rung (size only, F3, Weisfeiler-Lehman
on F4) x classifier (logistic regression, random forest, histogram gradient boosting) x
target (algorithm, family), with 5-block cross-validation over train + val of `aleatorio`
(configuration: `configs/experimentos/linea_base.yaml`). The summary is written to
`results/baseline/RESUMEN.md`; the test set is never read.

## Reproducing everything from scratch

Every step reads its configuration from `configs/` and logs to MLflow and the shared Optuna
storage (`make servidores` on one machine, `qcclass ping` on the others). The order below is the
one of the project; the decisions behind each step are in `docs/DECISIONES.md` and the analysis
plan, frozen before the test set was read, in `docs/PLAN_ANALISIS.md` (tag `preregistro-v1.1`).
Instead of regenerating the dataset and the models, the published packages can be extracted in
the repository root (see "Publication packages" below).

```bash
make install && source .venv/bin/activate
make dataset                     # F1-F7, splits and quality report (qcclass todo)
qcclass versionar --comprobar    # the files must match data/VERSION.json
qcclass linea-base               # phase 10: baseline studies (cross-validation only)
qcclass buscar-gnn               # phase 12: Optuna search of the GNN (resumable)
qcclass informe-busqueda-gnn
qcclass ablaciones-gnn           # phase 13: ablations (resumable)
qcclass informe-ablaciones-gnn
qcclass modelos-finales          # phase 15: GNN, seeds 100-109, every protocol
qcclass modelos-finales-linea-base
qcclass puesta-a-punto           # phase 16: explainability and unknown threshold, on val
qcclass evaluar-final --ensayo   # rehearsal on val
qcclass evaluar-final --evaluar-test   # phase 17: the single final evaluation (results/final/)
qcclass posterior                # phase 17b: post-hoc analyses (results/posterior/)
qcclass exportar-demo            # phase 18: data of QTaggerDemo (exports/demo/)
qcclass exportar-codigo          # phase 18: explained code of QTaggerDemo
qcclass empaquetar               # phase 18: publication packages (exports/publicacion/)
```

The test and unknown sets are read only by `evaluar-final --evaluar-test` and by the commands
that carry a post-hoc permit; every access is logged in `results/accesos_test.log`. GPU results
are not bit-identical across machines: the final figures are those of `results/final/`, and the
fingerprints of the evaluated models are in `results/final/modelos.json`.

### Publication packages

`qcclass empaquetar` (configuration `configs/publicacion.yaml`) writes two archives to
`exports/publicacion/`; nothing is uploaded:

* `qtagger-<dataset version>.tar.gz` (`qtagger-dataset-v1.1.tar.gz`), for Zenodo (CC BY 4.0):
  canonical circuits (QPY and QASM), `metadata.csv`, splits and cross-validation blocks, per-gate labels, label vocabulary
  and `VERSION.json`, with a record, the deposit metadata (`zenodo.json`, also written next to
  the archive) and the attribution and MIT notice of MQT Bench;
* `qtagger-modelos-finales.tar.gz` (MIT): the final models, their configurations and
  `mlflow_runs.csv`, a summary of every MLflow run.

Both are extracted in the repository root with `tar xzf <archive> --strip-components=1`,
which puts every file where the commands read it. Every file is checked for private IPs and local
home paths before it is written.

## Citation and licence

The code is released under the MIT licence (`LICENSE`); see `CITATION.cff` to cite it. The
circuits of origin `mqt` were generated with MQT Bench (Quetschlich, Burgholzer and Wille,
Quantum 7, 1062, 2023, https://doi.org/10.22331/q-2023-07-20-1062), distributed under the MIT
licence.

## Development

```bash
make lint       # ruff check .
make test       # pytest, skipping slow tests
make test-all   # pytest, including slow tests (notebook, whole pipeline)
```
