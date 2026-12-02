"""CPU smoke for the ProteusAI tool: the REAL library (ProteusAI at the pinned commit, patched as the Dockerfile patches it) runs in its own
Python 3.8 environment through the REAL train.py, on a synthetic CSV built in the tests. The one substitution: the ESM embedding is
esm2_8M (31 MB) instead of the built-in's esm2_650M (2.6 GB); ProteusAI computes that embedding and the random forest then trains on
one-hot encodings (`x="ohe"`), so the model, the folds, the search and the metrics are the real thing.

The real-path tests need a Python 3.8 environment holding ProteusAI (PROTEUS_TEST_PYTHON, see the README) and skip without it.
No data file is committed; the fixture is generated here.
"""

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("tamarind")

import train  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
WILD_TYPE = "MKTAYIAKQRQISFVKSH"


def write_training_csv(path: Path, n: int = 90, with_unscored_row: bool = True) -> Path:
    """Single and multiple mutants of one wild type with an additive fitness plus noise (made-up numbers)."""
    rng = random.Random(1)
    effect = {(i, a): rng.gauss(0, 1) for i in range(len(WILD_TYPE)) for a in AA}
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "enrichment", "note"])
        for _ in range(n):
            seq = list(WILD_TYPE)
            for _ in range(rng.randint(1, 4)):
                seq[rng.randrange(len(seq))] = rng.choice(AA)
            seq = "".join(seq)
            writer.writerow([seq, round(sum(effect[(i, a)] for i, a in enumerate(seq)) + rng.gauss(0, 0.3), 4), "x"])
        if with_unscored_row:
            writer.writerow([WILD_TYPE, "", "no score: dropped"])
    return path


# ---------------------------------------------------------------------------------------------- contract (runs in CI)


def test_decorated_block_is_what_the_platform_will_read():
    from tamarind.finetune.decorators import registered

    block = registered("training_run")["block"]
    assert block["objective"] == {"metric": "test/r2", "mode": "max"}
    assert block["hyperparameters"] == {}  # the built-in form has no training knobs; none is invented
    assert block["timeoutHours"] == 16
    assert block["artifact"] == "model"
    assert registered("predictor") is None  # no inference counterpart: nothing to serve
    plots = block["plots"]
    assert len(plots) <= 12 and {p["metric"] for p in plots} == {"val/r2", "test/r2"}
    config = json.loads((ROOT / "config.json").read_text())
    assert (config["gpuType"], config["memory"], config["cpu"]) == ("T4", "24Gi", 4)  # 16Gi is not a valid platform size
    inputs = {e["name"]: e for e in config["inputs"]}
    assert set(inputs) == {"csvFile", "sequenceColumn", "fitnessScoreColumn"}
    assert inputs["csvFile"]["type"] == "file" and inputs["csvFile"]["extension"] == ["csv"]


def test_the_patch_adds_exactly_one_hook_inside_the_fold_loop():
    patch = (ROOT / "patches" / "fold_events.patch").read_text()
    added = [line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert sum("_tamarind_fold_event(i + 1, val_r2)" in line for line in added) == 1
    assert not [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]  # nothing removed


def test_the_worker_is_python_3_8_syntax():
    import ast

    ast.parse((ROOT / "worker_proteus.py").read_text(), feature_version=(3, 8))
    assert "import tamarind" not in (ROOT / "worker_proteus.py").read_text()  # the SDK needs 3.10; the worker must not import it


def test_input_errors_exit_2_with_a_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.delenv("csvFile", raising=False)
    monkeypatch.setenv("sequenceColumn", "variant")
    monkeypatch.setenv("fitnessScoreColumn", "enrichment")
    with pytest.raises(SystemExit) as info:
        train.main()
    assert info.value.code == 2 and "Upload the training data" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------- the real library (needs the py38 env)


@pytest.fixture(scope="module")
def py38():
    python = os.environ.get("PROTEUS_TEST_PYTHON")
    if not python or not Path(python).exists():
        pytest.skip("set PROTEUS_TEST_PYTHON to a Python 3.8 interpreter with the patched ProteusAI installed (see the README)")
    probe = subprocess.run([python, "-c", "import sys, proteusAI; print(sys.version_info[:2])"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip(f"that interpreter cannot import proteusAI: {probe.stderr[-300:]}")
    return python


@pytest.fixture
def configured(monkeypatch, tmp_path, py38):
    csv_path = write_training_csv(tmp_path / "train.csv")
    monkeypatch.setattr(train, "PROTEUS_PYTHON", py38)
    monkeypatch.setattr(train, "EMBEDDING", "esm2_8M")
    monkeypatch.setenv("PROTEUS_TAIL_SECONDS", "0.2")
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("csvFile", str(csv_path))
    monkeypatch.setenv("sequenceColumn", "variant")
    monkeypatch.setenv("fitnessScoreColumn", "enrichment")
    return {"run_dir": tmp_path / "run", "csv": csv_path}


def test_a_real_run_reports_five_folds_then_the_held_out_scores_and_leaves_an_honest_artifact(configured):
    train.main()
    run_dir = configured["run_dir"]
    checked = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "test/r2:max", "--require-file", "search_results.csv",
         "--require-file", "fitted_ensemble.joblib", "--require-file", "tamarind_sidecar.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    folds = [r for r in rows if "val/r2" in r and "step" in r and "test/r2" not in r]
    assert [r["step"] for r in folds] == [1, 2, 3, 4, 5]  # one validation R2 per cross-validation fold, step = fold number
    at_end = [r for r in rows if r.get("step") == 5 and "test/r2" in r]
    assert at_end and "test/pearson" in at_end[0]  # the held-out scores sit at the checkpoint's step, so the registered artifact carries them
    summary = rows[-1]
    assert "step" not in summary and "final/test/r2" in summary and summary["final/best_step"] == 5
    record = json.loads((run_dir / "checkpoints.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 5 and record["metrics"]["test/r2"] == at_end[0]["test/r2"]
    chosen = Path(record["path"])
    assert {p.name for p in chosen.iterdir()} >= {"search_results.csv", "results.json", "splits.csv", "fitted_ensemble.joblib", "tamarind_sidecar.json"}
    results = json.loads((chosen / "results.json").read_text())
    assert results["n_sequences"] == 90  # the unscored row was dropped, as the built-in drops it
    assert results["n_train"] + results["n_test"] == 90 and results["k_folds"] == 5
    assert len(list(csv.DictReader((chosen / "search_results.csv").open()))) == results["n_search_results"] > 0
    datasets = {json.loads(line)["role"]: json.loads(line)["rows"] for line in (run_dir / "datasets.jsonl").read_text().splitlines()}
    assert datasets == {"train": results["n_train"], "test": results["n_test"]}
    sidecar = json.loads((chosen / "tamarind_sidecar.json").read_text())
    assert "not a servable model" in sidecar["note"]
    # the fitted ensemble loads in the ProteusAI environment: five forests
    loaded = subprocess.run(
        [train.PROTEUS_PYTHON, "-c", f"import joblib; m = joblib.load(r'{chosen / 'fitted_ensemble.joblib'}'); print(len(m), type(m[0]).__name__)"],
        capture_output=True, text=True,
    )
    assert loaded.stdout.split() == ["5", "RandomForestRegressor"], loaded.stdout + loaded.stderr[-500:]


def test_a_missing_column_is_refused_by_name_and_registers_nothing(configured, monkeypatch, capfd):
    monkeypatch.setenv("fitnessScoreColumn", "no_such_column")
    with pytest.raises(SystemExit) as info:
        train.main()
    assert info.value.code == 2
    assert "'no_such_column' not found in the CSV" in capfd.readouterr().err  # written by the worker process, so read the file descriptor
    assert not (configured["run_dir"] / "checkpoints.jsonl").exists()
