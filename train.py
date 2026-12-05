"""ProteusAI directed evolution (ML-assisted protein engineering), with live metrics. There is no predictor.

Port of the built-in `proteus` tool (tamarind-utils @ 902329d6f: run_scripts/run_proteus.py, get_inputs.py proteus()), reporting through
tm_track. Two interpreters, because ProteusAI's environment is Python 3.8 (torch 2.4.1, pinned by its environment.yml) and the Tamarind SDK
needs Python 3.10 or newer: this script runs in the SDK environment and starts worker_proteus.py in the ProteusAI environment as a
subprocess. The worker cannot import the SDK, so it reports through files: ProteusAI's cross-validation loop is patched
(patches/fold_events.patch) to append each fold's validation R2 to a CSV, which is tailed here into tm.log while the worker runs.

The tool trains a five-forest random-forest ensemble on the uploaded sequences and their measured fitness, then searches for improved
mutants with a genetic algorithm. Its product is search_results.csv; the platform registers the artifact folder (see _register).
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track

# The ProteusAI conda environment's interpreter; the image sets it (Dockerfile). Anything else is a mistake worth failing on.
PROTEUS_PYTHON = os.environ.get("PROTEUS_PYTHON", "/opt/conda/envs/proteusAI/bin/python")
EMBEDDING = os.environ.get("PROTEUS_EMBEDDING", "esm2_650M")  # the built-in's method; only tests override it (the 650M weights are 2.6 GB)
K_FOLDS = 5  # run_proteus.py: pai.Model(k_folds=5)
WORKER = Path(__file__).resolve().parent / "worker_proteus.py"
ARTIFACT_FILES = ("search_results.csv", "results.json", "splits.csv", "fitted_ensemble.joblib")


@tm.training_run(
    gpu="T4",            # the built-in tool's GPU (resource-configs.prod.yaml: proteus, pinned to T4): ESM2 embeddings run on it
    memory="24Gi",       # the built-in asks for 16Gi, which custom tools cannot declare (valid: 12, 24, ...); the next size up
    cpu=4,
    timeout_hours=16,    # the built-in default hard timeout
    # The built-in form exposes none: five folds, a random forest on one-hot encodings, a 650M-ESM embedding, a genetic-algorithm search, all
    # fixed in run_proteus.py. There is nothing to sweep, so none is invented here.
    hyperparameters={},
    # No natural objective (a random forest has no loss): test/r2, the held-out R2 of the fitted ensemble, is the one number the model
    # computes. There is one fit per run, so nothing is selected on it.
    objective=("test/r2", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/r2"},
        {"type": "distribution", "metric": "test/r2"},
    ],
)
def main():
    csv_path = _input_path("csvFile")
    sequence_column = (os.environ.get("sequenceColumn") or "").strip()
    fitness_column = (os.environ.get("fitnessScoreColumn") or "").strip()
    if not csv_path or not os.path.exists(csv_path):
        _refuse("Upload the training data: a CSV with a sequence column and a fitness score column.")
    if not sequence_column or not fitness_column:
        _refuse("Name the sequence column and the fitness score column.")
    if not Path(PROTEUS_PYTHON).exists():
        raise SystemExit(f"[proteus] the ProteusAI interpreter {PROTEUS_PYTHON} does not exist; the image sets PROTEUS_PYTHON.")

    # The architecture, because nothing pretrained is finetuned: the ensemble is a random forest on one-hot encodings
    # (model_type="rf", x="ohe"), and the baked ESM2 650M embeddings are computed and then never read (README).
    tm.base_model("proteusai-rf-ohe")

    run_dir = Path(tm.run_dir())
    work = Path(tempfile.mkdtemp(prefix="proteus-", dir=run_dir))
    results_dir = work / "results"
    fold_log = work / "folds.csv"
    command = [PROTEUS_PYTHON, str(WORKER), "--csv", csv_path, "--sequence-column", sequence_column,
               "--fitness-column", fitness_column, "--work", str(work / "scratch"), "--out", str(results_dir), "--embedding", EMBEDDING]
    # PROTEUS_FOLD_LOG is read by the patched fold loop inside ProteusAI. The tailer logs `val/r2` at step = fold number (1 to 5).
    env = {**os.environ, "PROTEUS_FOLD_LOG": str(fold_log)}
    tailer = tm_track.CsvTailer(fold_log, {"val_r2": "val/r2"}, step_column="fold",
                                poll_seconds=float(os.environ.get("PROTEUS_TAIL_SECONDS", "10"))).start()
    try:
        done = subprocess.run(command, env=env, check=False)
    finally:
        tailer.stop()
    if done.returncode != 0:
        raise SystemExit(done.returncode)  # 2 = an input error the worker already explained on stderr
    if not fold_log.exists():
        print("[proteus] WARNING: no cross-validation fold was reported (is patches/fold_events.patch applied to ProteusAI?)",
              file=sys.stderr, flush=True)

    results = json.loads((results_dir / "results.json").read_text())
    _log_datasets(results_dir / "splits.csv")
    _register(results, results_dir)


def _register(results: dict, results_dir: Path) -> None:
    """One checkpoint holding the run's results, and the held-out scores logged at its step so the registered artifact carries them.

    The built-in tool registers NO model (the website special-cases the built-in type), and has no inference counterpart. A custom tool must
    leave a non-empty artifact folder or the job fails, so this one saves what the run honestly produced: the search results (the product),
    the held-out metrics, which rows were fitted and held out, and the fitted five-forest ensemble. The ensemble is a joblib file that only
    loads with the image's scikit-learn; nothing in this repo serves it.
    """
    final = {f"test/{key}": results[name] for key, name in
             (("r2", "test_r2"), ("pearson", "test_pearson"), ("calibration_ratio", "calibration_ratio")) if results.get(name) is not None}
    sidecar = {
        "note": "A results bundle, not a servable model: this tool has no predictor. search_results.csv is the product.",
        "k_folds": K_FOLDS, "model_type": "rf", "representation": "ohe", "embedding_method": results.get("embedding_method"),
        "n_sequences": results.get("n_sequences"), "n_train": results.get("n_train"), "n_test": results.get("n_test"),
    }

    def save(path: Path) -> None:
        for name in ARTIFACT_FILES:
            shutil.copy2(results_dir / name, path / name)

    tm_track.save_checkpoint(K_FOLDS, final, save, sidecar=sidecar)
    tm_track.log_final(final, best_step=K_FOLDS)


def _log_datasets(splits_csv: Path) -> None:
    """Which sequences were fitted on and which were held out (a fingerprint and a count; never the rows)."""
    by_split: dict[str, list[str]] = {"train": [], "test": []}
    with splits_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_split.setdefault(row["split"], []).append(row["sequence"])
    for role, sequences in by_split.items():
        if sequences:
            tm_track.log_dataset_safe({"sequence": sequences}, role=role, name=f"proteus {role} sequences", key="sequence")


def _input_path(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    for folder in (Path("/app/inputs"), Path("inputs")):
        found = sorted(folder.glob(f"{name}.*")) if folder.is_dir() else []
        if found:
            return str(found[0])
    return ""


def _refuse(message: str) -> None:
    print(f"[proteus] input error: {message}", file=sys.stderr, flush=True)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
