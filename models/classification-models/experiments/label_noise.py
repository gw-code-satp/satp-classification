"""Label-noise test (issue #14): how much do coding errors in the training data cost?

The RA codes are the standard, and some of them are wrong. If adding known errors to the coded data barely moves
the model's test scores, errors of that size in the RA codes cost little, and recoding the training data would
not pay. If the scores fall steeply, it would.

Design. ConfliBERT (scr), the learning-curve setup (issue #4): the task's fixed test set, its stored validation
set, the 20-epoch cap with early stopping, the best epoch by the task's validation metric. Each run adds errors to
a share of the coded incidents (5, 10 or 20%) and trains as usual; the test set keeps its codes untouched, so every
run is scored against the same RA codes. Two training sizes: full data, and 1/8 of it (the small model of the
budget question). Run k uses seed k to draw the 1/8 subsample, to place the errors and to train, so its subsample
and training seed are those of learning-curve run k: the error-free comparison runs are the existing learning-curve
runs (learning-curves-epochs20/<task>/conflibert/<size>/seed-<k>/).

The errors. A coder's typical mistake is the wrong category, not a random 0/1 flip on every label (which would
swamp a rare label with false positives), so an error substitutes one code for another:
  - pick one of the incident's codes at random and remove it;
  - add one code it does not have, drawn in proportion to how common each code is in the coded data, so the
    count of each code stays about the same and errors fall mostly on common codes;
  - an incident with no code gains one (drawn the same way); "no target" is never added to an incident that
    keeps another target (it is exclusive in the target-type task).
For perpetrator (one class per incident) the class is replaced by another, drawn the same way.
Errors go into training and validation alike (both are coded data in a real project), never into test. The
errors are nested: one random order of the coded incidents per seed, with one substitution drawn for each, and a
share s corrupts the first s of that order. So the 10% run has the 5% run's errors plus as many again, and
differences between levels are not differences between random draws.
"5% noise" therefore means 5% of incidents carry one wrong code; the share of wrong 0/1 cells is far smaller.

Grid (one Slurm array task per run): 2 tasks x 2 sizes x 3 noise levels x 3 seeds = 36 runs.

Each run writes OUT/<task>/conflibert/<size>/noise-<pct>/seed-<k>/:
  test_predictions.csv          row number, hand codes and probabilities for each test incident (no text)
  validation_predictions.csv    the same for validation, with the codes the run trained against (errors included)
  train_rows.json               the training rows
  noise.json                    every substitution: row, part (train or validation), code removed, code added
  run.json                      settings, noise summary, validation history, best epoch, test scores, timing;
                                written last, so a run with run.json is finished and is skipped if run again

Run from models/classification-models/:
  python -m experiments.label_noise --list
  python -m experiments.label_noise --point 0 --out RESULTS
  python -m experiments.label_noise --point 0 --out /tmp/ln --smoke     # tiny model, a few rows, CPU check
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import (MODELS, SMOKE_MODEL, TASKS, environment, free_gpu, load_split, load_task, prediction_table,
                     scores, targets, train_and_predict)
from .learning_curve import SIZES, subsample

NOISE_TASKS = ["target-type", "action-type"]
NOISE_SIZES = ["full", "1-8"]
NOISE_LEVELS = [5, 10, 20]   # percent of coded incidents with one wrong code
SEEDS = [1, 2, 3]
MODEL = "conflibert"
GRID = [(task, size, pct, seed) for task in NOISE_TASKS for size in NOISE_SIZES for pct in NOISE_LEVELS
        for seed in SEEDS]
SETTINGS = {"epochs": 20}   # as the main learning-curve runs; min_epochs 5 and patience 2 from common.TRAINING


# --- the errors ------------------------------------------------------------------------------------------------

def substitutions(coded, task, seed):
    """One random order of the coded incidents and one substitution per incident, in that order.
    Returns a list of (row, removed, added); removed is None when an incident with no code gains one."""
    t = TASKS[task]
    rng = np.random.default_rng(seed)
    order = rng.permutation(coded.index.to_numpy())
    out = []
    if t["kind"] == "single":
        column, labels = t["label_column"], t["labels"]
        share = coded[column].value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
        for row in order:
            current = coded.at[row, column]
            p = np.where(np.array(labels) == current, 0, share)
            out.append((row, current, labels[rng.choice(len(labels), p=p / p.sum())]))
        return out
    labels = t["labels"]
    y = coded[labels].to_numpy().astype(int)
    share = y.mean(axis=0)
    exclusive = t.get("exclusive_label")
    position = {row: i for i, row in enumerate(coded.index)}
    for row in order:
        has = y[position[row]].astype(bool)
        removed = labels[rng.choice(np.flatnonzero(has))] if has.any() else None
        keeps_other = has.sum() - (removed is not None) > 0
        allowed = ~has & ~((np.array(labels) == exclusive) & keeps_other)
        p = np.where(allowed, share, 0)
        out.append((row, removed, labels[rng.choice(len(labels), p=p / p.sum())]))
    return out


def corrupt(coded, task, pct, seed):
    """coded with one wrong code in pct percent of its incidents (the first ones in the seed's order)."""
    t = TASKS[task]
    subs = substitutions(coded, task, seed)[:round(len(coded) * pct / 100)]
    noisy = coded.copy()
    for row, removed, added in subs:
        if t["kind"] == "single":
            noisy.at[row, t["label_column"]] = added
        else:
            if removed is not None:
                noisy.at[row, removed] = 0
            noisy.at[row, added] = 1
    return noisy, subs


def summary(clean, noisy, task, subs):
    """Counts of each code before and after, and the share of incidents and of 0/1 cells changed."""
    t = TASKS[task]
    if t["kind"] == "single":
        before = clean[t["label_column"]].value_counts().reindex(t["labels"], fill_value=0)
        after = noisy[t["label_column"]].value_counts().reindex(t["labels"], fill_value=0)
        cells = len(subs) * 2 / (len(clean) * len(t["labels"]))
    else:
        before, after = clean[t["labels"]].sum(), noisy[t["labels"]].sum()
        cells = float((clean[t["labels"]].to_numpy() != noisy[t["labels"]].to_numpy()).mean())
    return {"incidents_changed": len(subs), "share_of_incidents": round(len(subs) / len(clean), 4),
            "share_of_cells": round(cells, 5),
            "counts": {l: {"before": int(before[l]), "after": int(after[l])} for l in t["labels"]}}


# --- one run ---------------------------------------------------------------------------------------------------

def run(task, size, pct, seed, out, smoke=False, quick=False):
    point = Path(task) / MODEL / size / f"noise-{pct}" / f"seed-{seed}"
    run_dir = Path(out) / point
    if (run_dir / "run.json").exists():
        print(f"done already, skipping: {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    df = load_task(task)
    split = load_split(task)
    train, val, test = (df.loc[split[k]] for k in ("train", "validation", "test"))
    train = subsample(task, train, size, seed)   # the same incidents as learning-curve run `seed`
    settings = dict(SETTINGS)
    if smoke or quick:
        train, val, test = train.head(48), val.head(32), test.head(32)
        settings.update({"epochs": 2, "min_epochs": 0, "max_length": 64, "batch_size": 8})

    coded = pd.concat([train, val])
    noisy, subs = corrupt(coded, task, pct, seed)
    noisy_train, noisy_val = noisy.loc[train.index], noisy.loc[val.index]
    in_train = set(train.index)
    noise_info = summary(coded, noisy, task, subs)
    (run_dir / "noise.json").write_text(json.dumps(
        [{"row": int(r), "part": "train" if r in in_train else "validation", "removed": a, "added": b}
         for r, a, b in subs]))

    model_id = SMOKE_MODEL if smoke else MODELS[MODEL]
    print(f"\n=== {task} | {MODEL} | size {size}: {len(train)} training, {len(val)} validation | noise {pct}%: "
          f"{len(subs)} incidents changed | seed {seed}", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="ln-"))
    try:
        try:
            probs, record, trainer, tokenizer = train_and_predict(task, model_id, noisy_train, noisy_val,
                                                                  {"test": test}, seed, work_dir, settings)
        except torch.OutOfMemoryError:
            free_gpu()
            print("  out of GPU memory: retrying with half-size batches, gradients added in pairs", flush=True)
            settings["accumulation"] = 2
            probs, record, trainer, tokenizer = train_and_predict(task, model_id, noisy_train, noisy_val,
                                                                  {"test": test}, seed, work_dir, settings)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    test_scores = scores(targets(test, task), probs["test"], task)
    prediction_table(test.index, targets(test, task), probs["test"], task).to_csv(
        run_dir / "test_predictions.csv", index=False)
    prediction_table(val.index, targets(noisy_val, task), probs["validation"], task).to_csv(
        run_dir / "validation_predictions.csv", index=False)
    (run_dir / "train_rows.json").write_text(json.dumps(sorted(int(i) for i in train.index)))

    info = {"task": task, "model": MODEL, "model_id": model_id[0], "model_version": model_id[1], "size": size,
            "fraction": SIZES[size], "noise_pct": pct, "seed": seed, "n_train": len(train),
            "n_validation": len(val), "n_test": len(test), "noise": noise_info,
            "check_run": "smoke" if smoke else "quick" if quick else None, **record,
            "validation_scores_noisy_codes": scores(targets(noisy_val, task), probs["validation"], task),
            "test_scores": test_scores, "environment": environment()}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2))
    main_metric = "f1_weighted" if TASKS[task]["kind"] == "single" else "micro_f1"
    print(f"best epoch {record['best_epoch']} of {record['epochs_run']}; test {main_metric} "
          f"{test_scores[main_metric]:.4f}, macro AP {test_scores['ap_macro']:.4f}; "
          f"{record['train_minutes']:.1f} min", flush=True)
    del trainer, tokenizer, probs
    free_gpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered runs and stop")
    ap.add_argument("--point", type=int, help="run number i of the grid")
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--size", choices=list(SIZES))
    ap.add_argument("--noise", type=int, help="percent of coded incidents given one wrong code")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--smoke", action="store_true", help=f"CPU check: {SMOKE_MODEL[0]}, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows, 2 epochs")
    a = ap.parse_args()

    if a.list:
        for i, (task, size, pct, seed) in enumerate(GRID):
            print(f"{i:3d}  {task:12s} {size:5s} noise {pct:2d}%  seed {seed}")
        return
    if a.point is not None:
        task, size, pct, seed = GRID[a.point]
    elif a.task and a.size and a.noise is not None and a.seed:
        task, size, pct, seed = a.task, a.size, a.noise, a.seed
    else:
        ap.error("give --point, or --task, --size, --noise and --seed")
    if not a.out:
        ap.error("--out is required")
    run(task, size, pct, seed, a.out, a.smoke, a.quick)


if __name__ == "__main__":
    main()
