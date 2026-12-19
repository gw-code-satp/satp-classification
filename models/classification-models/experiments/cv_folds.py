"""Five cross-validation folds for the rare-category experiments (issue #6), stored in data/splits/cv-folds.json.

Every incident is in exactly one fold. Round k trains on the other four folds and predicts fold k, so stacking the
five rounds gives every incident one prediction from a model that never saw it. Within each round about 10% of
the four training folds is held out as validation (best epoch, temperature, cutoffs); those rows are stored too,
so every strategy and model sees the same training, validation and held-out incidents in each round.

One set of folds serves both data files: action_type.csv and target_type.csv hold the same 9,921 incidents in the
same row order (checked below), so the folds are stratified on both tasks' labels at once, 7 action types and the
16 target labels (9 target types plus the 7 civilian subtypes), by iterative stratification (Sechidis et al. 2011;
written out in stratified_groups below).
The civilian-only comparison uses the same folds, restricted to incidents coded with a civilian target.

Near-duplicate summaries stay together: summaries that share their first 120 characters (17 pairs: 3 identical
reports and 14 that coders split into two incidents or that share an opening) are put in the same fold, and in the
same part (training or validation) within a round, so no model is scored on an incident whose twin it trained on.

Run from models/classification-models/:
  python -m experiments.cv_folds            # writes data/splits/cv-folds.json
  python -m experiments.cv_folds --check    # rebuilds and compares with the stored file, writes nothing
"""

import argparse
import json

import numpy as np
import pandas as pd
from .common import DATA, SPLITS, TASKS, TEXT, sha256

SEED = 2026
N_FOLDS = 5
VALIDATION_SHARE = 0.10
TWIN_PREFIX = 120   # characters: summaries sharing this many opening characters are treated as one report
FILES = ["action_type.csv", "target_type.csv"]
PATH = SPLITS / "cv-folds.json"


def load():
    """Both files, checked to hold the same incidents in the same order, joined into one frame of labels."""
    action, target = (pd.read_csv(DATA / f) for f in FILES)
    if len(action) != len(target) or not (action[TEXT].values == target[TEXT].values).all():
        raise SystemExit("action_type.csv and target_type.csv no longer hold the same summaries in the same order.")
    labels = TASKS["action-type"]["labels"] + TASKS["target-type-16"]["labels"]
    df = pd.concat([action[TASKS["action-type"]["labels"]], target[TASKS["target-type-16"]["labels"]]], axis=1)
    df[TEXT] = action[TEXT]
    return df, labels


def twin_groups(texts):
    """A group number per row: rows whose summaries share their first TWIN_PREFIX characters share a number."""
    key = texts.str.strip().str[:TWIN_PREFIX]
    return pd.Series(pd.factorize(key)[0], index=texts.index)


def stratified_groups(y_groups, n_splits, shares=None, seed=SEED):
    """Iterative stratification (Sechidis, Tsoumakas and Vlahavas 2011) over groups, one row of 0/1 labels per
    group. Returns a fold number (0 .. n_splits-1) per group.

    Each fold wants its share of every label's positives. Repeatedly take the label with the fewest positives
    still unassigned, and give each of its groups (in random order) to the fold that still wants the most of
    that label; ties go to the fold that still wants the most groups overall, then at random. Groups with no
    labels fill the folds' remaining sizes. Rare labels are therefore placed first and split most evenly.
    Written out here because scikit-multilearn's IterativeStratification balanced the common labels to within
    one incident but left Mining Company at 10 to 17 per fold."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_groups, dtype=bool)
    shares = np.full(n_splits, 1 / n_splits) if shares is None else np.asarray(shares, dtype=float)
    want_label = np.outer(shares, y.sum(axis=0)).astype(float)   # fold x label
    want_size = shares * len(y)
    fold = np.full(len(y), -1)
    left = np.ones(len(y), dtype=bool)
    while left.any():
        remaining = y[left].sum(axis=0)
        if remaining.sum() == 0:   # only groups without labels are left
            for i in rng.permutation(np.flatnonzero(left)):
                k = int(np.argmax(want_size + rng.random(n_splits) * 1e-9))
                fold[i], want_size[k] = k, want_size[k] - 1
            break
        label = int(np.argmin(np.where(remaining > 0, remaining, np.inf)))
        for i in rng.permutation(np.flatnonzero(left & y[:, label])):
            best = np.flatnonzero(want_label[:, label] == want_label[:, label].max())
            if len(best) > 1:
                best = best[want_size[best] == want_size[best].max()]
            k = int(rng.choice(best))
            fold[i], left[i] = k, False
            want_label[k] -= y[i]
            want_size[k] -= 1
    return fold


def build():
    df, labels = load()
    groups = twin_groups(df[TEXT])
    # One row of labels per group: a group has a label if any of its incidents does
    y_groups = df[labels].groupby(groups).max().sort_index().to_numpy()
    group_fold = stratified_groups(y_groups, N_FOLDS)
    fold = group_fold[groups.to_numpy()]

    rounds = []
    for k in range(N_FOLDS):
        train_groups = np.flatnonzero(group_fold != k)
        # 10% of the training groups as validation, stratified the same way; seed differs by round
        part = stratified_groups(y_groups[train_groups], 2, [VALIDATION_SHARE, 1 - VALIDATION_SHARE], SEED + k + 1)
        val_groups = set(train_groups[part == 0])
        in_val = groups.isin(val_groups).to_numpy()
        rows = np.arange(len(df))
        rounds.append({"round": k + 1,
                       "train": rows[(fold != k) & ~in_val].tolist(),
                       "validation": rows[(fold != k) & in_val].tolist(),
                       "heldout": rows[fold == k].tolist()})
    return df, labels, groups, fold, rounds


def describe(df, labels, fold, rounds):
    counts = pd.DataFrame({f"fold {k + 1}": df.loc[fold == k, labels].sum() for k in range(N_FOLDS)})
    counts["all"] = df[labels].sum()
    print(counts.to_string())
    for r in rounds:
        print(f"round {r['round']}: train {len(r['train'])}, validation {len(r['validation'])}, "
              f"held out {len(r['heldout'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the stored folds; write nothing")
    a = ap.parse_args()

    df, labels, groups, fold, rounds = build()
    describe(df, labels, fold, rounds)
    twins = groups[groups.duplicated(keep=False)]
    split_twins = sum(len(set(fold[twins.index[twins == g]])) > 1 for g in twins.unique())
    print(f"twin groups: {twins.nunique()} ({len(twins)} incidents); split across folds: {split_twins}")
    assert split_twins == 0
    for r in rounds:
        assert not set(r["train"]) & set(r["validation"]) and not set(r["train"]) & set(r["heldout"])
        assert len(r["train"]) + len(r["validation"]) + len(r["heldout"]) == len(df)

    out = {"how": __doc__.split("\n\n")[1].replace("\n", " "), "seed": SEED, "n_folds": N_FOLDS,
           "validation_share": VALIDATION_SHARE, "twin_prefix_chars": TWIN_PREFIX, "stratified_on": labels,
           "data_sha256": {f: sha256(DATA / f) for f in FILES}, "fold": [int(f) + 1 for f in fold],
           "rounds": rounds}
    if a.check:
        stored = json.loads(PATH.read_text())
        same = all(stored[k] == out[k] for k in ("fold", "rounds", "data_sha256"))
        print(f"same as {PATH.relative_to(DATA.parent)}: {same}")
        if not same:
            raise SystemExit(1)
    else:
        PATH.write_text(json.dumps(out))
        print(f"wrote {PATH.relative_to(DATA.parent)}")


def load_folds():
    """The stored folds. Stops if either data file has changed since they were made (row numbers would be wrong)."""
    folds = json.loads(PATH.read_text())
    for f, digest in folds["data_sha256"].items():
        if sha256(DATA / f) != digest:
            raise SystemExit(f"data/{f} has changed since {PATH.name} was made; the stored row numbers no longer "
                             "match. Stopping.")
    return folds


if __name__ == "__main__":
    main()
