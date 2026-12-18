"""Rebuild the paper's train / validation / test splits and store them in data/splits/ (issue #1).

Every rerun reads the stored splits, so no rerun depends on a random draw again. Each file holds the row numbers
of the task's data file (no text) and the data file's SHA-256, so a changed data file is caught.

How each split is rebuilt:

  perpetrator   perpetrator.ipynb's procedure (deterministic): drop missing and duplicate rows, shuffle with
                seed 42, then 80 / 10 / 10 stratified by class with seed 42. Matches the paper's test set.
  action-type   create_fixed_splits() with seed 42 (now seeded inside the function). Matches the paper's test set.
  target-type   the paper's split cannot be redrawn (it depended on whatever had used NumPy's random generator
                earlier in the session), so the test set is pinned to the paper's 982 incidents, read from the
                paper's prediction file, and validation is drawn from the rest as create_fixed_splits() draws it.
                The paper's validation set is unknown; this one has the same size and method.

Each check compares with the paper's test set for ConfliBERT at full data, and the script stops if one fails.

Run from models/classification-models/:
  python -m experiments.splits            # writes data/splits/<task>.json for the three tasks
  python -m experiments.splits --check    # rebuilds and compares with the stored files, writes nothing
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from skmultilearn.model_selection import IterativeStratification

from .common import CODE, DATA, PAPER_RESULTS, SPLITS, TASKS, TEXT, load_task, numpy_seed, sha256

sys.path.insert(0, str(CODE))
from utils.multilabel_utils import create_fixed_splits  # noqa: E402

SEED = 42
PAPER_MODEL = "snowood1/ConfliBERT-scr-cased"


def paper_rows(task):
    """The paper's test set: row numbers for action and target type; texts, in order, for perpetrator
    (its prediction file has no row numbers)."""
    file = {"perpetrator": "perpetrator_predictions.csv", "action-type": "actiontype_test1_predictions.csv",
            "target-type": "targettype_test1_predictions.csv"}[task]
    p = pd.read_csv(PAPER_RESULTS / file)
    p = p[(p["model"] == PAPER_MODEL) & (p["fraction"] == 1.0)]
    return p[TEXT].tolist() if task == "perpetrator" else p["original_idx"].astype(int).tolist()


def perpetrator():
    df = load_task("perpetrator")
    df = df.sample(frac=1, random_state=SEED)   # keeps the row numbers as the index
    label = TASKS["perpetrator"]["label_column"]
    train, rest = train_test_split(df, test_size=0.2, stratify=df[label], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[label], random_state=SEED)
    matches = test[TEXT].tolist() == paper_rows("perpetrator")
    return train, val, test, matches


def action_type():
    df = load_task("action-type")
    train, val, test = create_fixed_splits(df, TASKS["action-type"]["labels"], test_size=0.1, val_size=0.111,
                                           random_state=SEED)
    matches = set(test.index) == set(paper_rows("action-type"))
    return train, val, test, matches


def target_type():
    labels = TASKS["target-type"]["labels"]
    df = load_task("target-type")
    test_rows = paper_rows("target-type")
    test = df.loc[test_rows]
    rest = df.sample(frac=1, random_state=SEED).drop(index=test_rows)
    with numpy_seed(SEED):
        strat = IterativeStratification(n_splits=2, order=1, sample_distribution_per_fold=[1 - 0.111, 0.111])
        val_idx, train_idx = next(strat.split(rest[TEXT].values, rest[labels].values))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]
    return train, val, test, True   # pinned, so it matches by construction


BUILD = {"perpetrator": perpetrator, "action-type": action_type, "target-type": target_type}
HOW = {
    "perpetrator": "perpetrator.ipynb's procedure: drop missing and duplicate rows; shuffle (seed 42); "
                   "80/10/10 stratified by class (seed 42).",
    "action-type": "create_fixed_splits(test_size=0.1, val_size=0.111, random_state=42), iterative "
                   "stratification seeded inside the function.",
    "target-type": "Test set pinned to the paper's 982 incidents (original_idx in "
                   "papers/classification/results/targettype_test1_predictions.csv); validation drawn from the "
                   "rest by iterative stratification (11.1%, NumPy seed 42), as create_fixed_splits() draws it.",
}


def overlap(train, val, test):
    """Test incidents whose exact text also appears in training, and in validation. The data have three SATP
    summaries that each appear in two adjacent rows with different codes (coders split one report into two
    incidents); the paper's splits did not keep such pairs together."""
    return {"test_in_train": int(test[TEXT].isin(set(train[TEXT])).sum()),
            "test_in_validation": int(test[TEXT].isin(set(val[TEXT])).sum()),
            "validation_in_train": int(val[TEXT].isin(set(train[TEXT])).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the stored splits; write nothing")
    a = ap.parse_args()
    SPLITS.mkdir(exist_ok=True)

    for task, build in BUILD.items():
        train, val, test, matches = build()
        dupes = overlap(train, val, test)
        print(f"{task:12s} train {len(train):5d}  validation {len(val):4d}  test {len(test):4d}  "
              f"test set matches the paper's: {matches}  shared texts: {dupes}")
        if not matches:
            raise SystemExit(f"{task}: the rebuilt test set differs from the paper's. Stopping.")
        split = {"task": task, "data_file": f"data/{TASKS[task]['file']}",
                 "data_sha256": sha256(DATA / TASKS[task]["file"]), "how": HOW[task],
                 "shared_texts": dupes,
                 "train": sorted(int(i) for i in train.index), "validation": sorted(int(i) for i in val.index),
                 "test": sorted(int(i) for i in test.index)}
        path = SPLITS / f"{task}.json"
        if a.check:
            stored = json.loads(path.read_text())
            same = all(stored[k] == split[k] for k in ("train", "validation", "test", "data_sha256"))
            print(f"{'':12s} same as {path.relative_to(DATA.parent)}: {same}")
            if not same:
                raise SystemExit(1)
        else:
            path.write_text(json.dumps(split))
            print(f"{'':12s} wrote {path.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
