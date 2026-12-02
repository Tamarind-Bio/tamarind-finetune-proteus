"""ProteusAI directed-evolution run, executed by the `proteusAI` conda interpreter (Python 3.8).

PORTED from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code):
  run_scripts/run_proteus.py   the library calls below, unchanged: pai.Library(...), library.compute(esm2_650M, batch 32),
                               pai.Model(k_folds=5, model_type="rf", x="ohe"), model.train(), model.search(optim_problem="max")
  get_inputs.py proteus()      prepare(): keep [sequence, fitness] columns, rename to Sequence/Data, drop rows with no fitness,
                               add the Description ids
This file must run under Python 3.8 and must NOT import the Tamarind SDK (which needs 3.10 or newer): it reports through plain files that
train.py reads: the fold log (PROTEUS_FOLD_LOG, written by patches/fold_events.patch inside ProteusAI's fold loop), results.json,
splits.csv, search_results.csv and fitted_ensemble.joblib in the output folder.

What differs from the built-in script: arguments instead of the fixed paths; the library's per-user folder is always created in the
work folder (the built-in does that only for jobs with a folder of their own); the ESM embedding method is an argument whose default is the
built-in's (the tests use the 8M model: the 650M weights are 2.6 GB); and the extra files above are written.
"""

import argparse
import csv
import json
import os
import sys

EXIT_INPUT_ERROR = 2


def fail(message):
    print(f"[proteus] input error: {message}", file=sys.stderr, flush=True)
    sys.exit(EXIT_INPUT_ERROR)


def prepare(csv_path, sequence_column, fitness_column, out_csv):
    """get_inputs.proteus: the two columns, renamed, rows without a fitness value dropped, a Description id per row."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    missing = [c for c in (sequence_column, fitness_column) if c not in df.columns]
    if missing:
        fail(f"column(s) {', '.join(repr(c) for c in missing)} not found in the CSV. Columns: {', '.join(map(str, df.columns))}")
    df = df[[sequence_column, fitness_column]].copy()
    df.columns = ["Sequence", "Data"]
    df = df.dropna(subset=["Data"])  # Drop rows where 'Data' is NaN
    df = df[~df["Data"].isna()]  # Drop rows where 'Data' is NA
    if len(df) == 0:
        fail("no rows with a fitness value")
    pad = len(str(len(df)))
    df["Description"] = [f"seq_{i + 1:0{pad}d}" for i in range(len(df))]
    df.to_csv(out_csv, index=False)
    return len(df)


def first_number(value):
    """scipy's pearsonr returns a (statistic, p-value) pair or a result object depending on the version."""
    try:
        return float(value[0])
    except (TypeError, IndexError):
        return float(getattr(value, "statistic", value))


def finite(value):
    value = float(value)
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def run(args):
    os.makedirs(args.out, exist_ok=True)
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    dataset = os.path.join(work, "input.csv")
    n_rows = prepare(args.csv, args.sequence_column, args.fitness_column, dataset)

    # A folder of its own for the library's per-user store (embeddings, splits, models, reloaded by sequence name). Library.__init__ fails on a
    # user folder it has to create itself (initialize_user reads seqs before they are set), so the guest folder is made first.
    user_root = os.path.join(work, "ProteusAI", "usrs")
    os.makedirs(os.path.join(user_root, "guest"), exist_ok=True)

    import joblib
    import proteusAI as pai

    library = pai.Library(
        user_root=user_root,
        source=dataset,
        seqs_col="Sequence",
        y_col="Data",
        y_type="num",
        names_col="Description",
    )
    library.compute(method=args.embedding, batch_size=32)
    model = pai.Model(library=library, k_folds=5, model_type="rf", x="ohe")
    model.train()
    out = model.search(optim_problem="max")
    out.to_csv(os.path.join(args.out, "search_results.csv"))

    results = {
        "n_sequences": n_rows,
        "k_folds": 5,
        "embedding_method": args.embedding,
        "test_r2": finite(model.test_r2),
        "test_pearson": finite(first_number(model.test_pearson)),
        "calibration_ratio": finite(model.calibration_ratio) if getattr(model, "calibration_ratio", None) is not None else None,
        "n_train": len(model.train_data) + len(model.val_data),
        "n_test": len(model.test_data),
        "n_search_results": int(len(out)),
    }
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # which rows were fitted on and which held out; the five cross-validation folds shuffle the fitted rows (train + validation: with no
    # grid search ProteusAI merges them), so there is no single validation set
    with open(os.path.join(args.out, "splits.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "sequence", "split"])
        for split, proteins in (("train", list(model.train_data) + list(model.val_data)), ("test", list(model.test_data))):
            for protein in proteins:
                writer.writerow([protein.name, protein.seq, split])

    # the five fitted random forests (a list of sklearn RandomForestRegressor); only loadable with the same sklearn, i.e. in this environment
    joblib.dump(model._model, os.path.join(args.out, "fitted_ensemble.joblib"), compress=3)
    print(json.dumps(results), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--csv", required=True)
    parser.add_argument("--sequence-column", required=True)
    parser.add_argument("--fitness-column", required=True)
    parser.add_argument("--work", required=True, help="scratch folder (the prepared CSV and the library's per-user store)")
    parser.add_argument("--out", required=True, help="folder for search_results.csv, results.json, splits.csv, fitted_ensemble.joblib")
    parser.add_argument("--embedding", default="esm2_650M", help="the built-in tool's method; tests use esm2_8M")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
