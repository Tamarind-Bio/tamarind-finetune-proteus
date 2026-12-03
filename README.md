# ML-assisted Directed Evolution (ProteusAI), finetuning tool

Train a random-forest ensemble on your measured protein sequences and fitness scores with
[ProteusAI](https://github.com/jonfunk21/ProteusAI), search for improved mutants with a genetic algorithm, and watch the
cross-validation and held-out R2 on Tamarind. Open source; fork it to change the training.

It is a port of Tamarind's built-in **ML-assisted Directed Evolution** tool (`proteus`). **There is no predictor**: the built-in tool has
no inference counterpart and registers no model, so this repo serves nothing. Its product is `search_results.csv`.

**Status: the real ProteusAI library, the patch, the Python 3.8 / SDK split and the reporting were run on CPU. The Dockerfile has never
been built** (see "Not built or run").

## What it trains

You upload a CSV with one row per measured sequence, name the sequence column and the numeric fitness score column (higher is better),
and the tool runs the same steps as the built-in one:

1. keeps the two columns, drops rows with no score, numbers the rest `seq_1`, `seq_2`, ...;
2. embeds the sequences with ESM2 650M (batch 32) on the GPU;
3. fits a **random forest on one-hot encodings** with 5-fold cross-validation (`k_folds=5`, `model_type="rf"`, `x="ohe"`), giving an ensemble
   of five forests; ProteusAI's default "smart" split holds out a test set, the rest (train and validation) is what the folds shuffle;
4. searches for improved mutants of the data with the genetic algorithm (`optim_problem="max"`, ProteusAI's defaults: 10000 evaluations,
   expected-improvement acquisition) and writes them to `search_results.csv`.

Input format: `csvFile` is a `.csv` with a header row; `sequenceColumn` and `fitnessScoreColumn` are the exact names of two of its columns
(other columns are ignored). Sequences should be the same length (the search mutates positions of the existing sequences).

## Settings

No hyperparameters: the built-in form has none (the library's choices are fixed in its script), so none is invented and there is nothing
to sweep. Inputs: `csvFile`, `sequenceColumn`, `fitnessScoreColumn`.

## What it reports

- Live: `val/r2`, one point per cross-validation fold (step = fold number, 1 to 5): the R2 of each forest on its held-out fold.
- At the end, logged at step 5 (the checkpoint's step, so the registered artifact carries them) and as a final summary:
  `test/r2`, `test/pearson`, `test/calibration_ratio` (the share of held-out points whose error is within the 90% conformal interval width, which ProteusAI computes on that same held-out set).
- **Objective: `test/r2`, max.** There is no loss and no natural objective; the held-out R2 is the one number the model computes. There is one
  fit per run, so nothing is selected on the test set; the number is the score of the ensemble the run produced.
- Datasets (`tm.log_dataset`): `train` (the rows the forests were fitted on: ProteusAI's train and validation rows together, because
  with no grid search it merges them) and `test`, fingerprinted by sequence. There is no single validation set: the five folds are
  shuffled subsets of the training rows (seed 42), so `val/r2` is a cross-validation score, not a score on a fixed validation set.

## The registered artifact (a decision, and a behaviour addition)

The platform needs a non-empty artifact folder or the run fails, and the built-in tool registers no model. This tool registers one
checkpoint at step 5 holding what the run honestly produced: `search_results.csv` (the product), `results.json` (the held-out metrics and
row counts), `splits.csv` (which sequences were fitted on and held out), `fitted_ensemble.joblib` (the five fitted random forests, loadable
only with the image's scikit-learn in the ProteusAI environment) and `tamarind_sidecar.json`. It is a results bundle, not a servable
model: nothing in this repo loads it. The website suppresses the model row for the built-in `proteus` type only, so a run of this tool
will show up as a model in the platform's model list.

## Python 3.8 and the SDK (how it was resolved)

ProteusAI's environment is Python 3.8 with torch 2.4.1 (its `environment.yml`); the Tamarind SDK needs Python 3.10 or newer, so the SDK
cannot be installed into that environment. Two interpreters instead of an upgrade:

- `train.py` runs in the SDK environment (Python 3.11 in the image), declares the run, and starts `worker_proteus.py` in the ProteusAI
  environment as a subprocess (`PROTEUS_PYTHON`).
- The worker cannot import the SDK, so it reports through files. ProteusAI's cross-validation loop is patched
  (`patches/fold_events.patch`, applied to the pinned upstream checkout; it adds one function and one call, removes nothing) to append each
  fold's validation R2 to a CSV; `train.py` tails that file with `tm_track.CsvTailer` into `tm.log` while the worker runs, then reads
  `results.json` and `splits.csv`.
- Why not upgrade the environment: the random forest, its numerics and torch would all move under the numbers this tool reports, and that
  was not tested. In the test run below the worker ran on Python 3.8.20 and the parent on 3.12.

## Differences from the built-in Tamarind tool

- **Memory 24Gi** (the built-in asks for 16Gi, which custom tools cannot declare). T4, 4 CPUs, 16 h timeout as the built-in.
- **A registered artifact** (above). The built-in registers nothing and writes only `search_results.csv`.
- **The patch** and the two-interpreter split, for live metrics. The library calls are the built-in script's.
- The library's per-user folder (embeddings, splits, models) is always created in the run's scratch folder, as the built-in does for jobs
  with a folder of their own.
- Extra outputs: `results.json`, `splits.csv`, `fitted_ensemble.joblib`.
- Not changed, though it looks wrong: the ESM2 650M embeddings are computed and then not read, because the model trains on one-hot
  encodings (`x="ohe"`); the built-in tool does the same, and so does this one.

## Not built or run

- `docker build`; the conda environment from `environment.yml` (the Dockerfile applies the same edits the built-in image applies and
  asserts the CUDA build of torch); ESM2 650M weights (2.6 GB, never downloaded here); a GPU run; the full-size search at scale.
- What WAS run: the real ProteusAI at `b4584dc` (the audited commit) with the patch, on Python 3.8.20 with torch 2.4.1 (CPU), on a
  90-row synthetic CSV with the 8M ESM2 model standing in for the 650M one (the only substitution; ProteusAI computes that embedding and
  does not use it for the forest). The tests in `tests/test_smoke.py`.

## Upstream and licences

Upstream code: [ProteusAI](https://github.com/jonfunk21/ProteusAI) at `b4584dc9c64334ac0cf5e8f9fee54878aa1fb735` (MIT), cloned and patched
at image build; `worker_proteus.py` is ported from Tamarind's `tamarind-utils` at commit `902329d6f` (`run_scripts/run_proteus.py`,
`get_inputs.py`). Weights: ESM2 (fair-esm, MIT code; the weights' Hugging Face card read MIT in the audit, not re-read here), fetched
from `dl.fbaipublicfiles.com` at image build.

## Develop locally (CPU, no Docker)

```bash
# contract tests only (what CI runs)
uv run --python 3.12 --with pytest \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz pytest tests -q
# the real library: a Python 3.8 environment with ProteusAI checked out at b4584dc, patched, and installed with its dependencies
#   git apply patches/fold_events.patch   (inside the checkout; then pip install --no-deps -e <checkout>)
PROTEUS_TEST_PYTHON=/path/to/py38/bin/python uv run --python 3.12 --with pytest \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz pytest tests -q
```

`tests/` build the CSV in code; no data file is committed. `tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind
finetuning repos and identical in each.
