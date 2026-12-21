"""Learning curves (issue #4): 9 models x 3 tasks x 6 training sizes x 5 seeds = 810 runs.

The test and validation sets stay fixed (data/splits/, the paper's); only the training data shrinks. Run k
(k = 1..5) uses seed k twice: to draw its training subsample and to train (head weights, dropout, batch order).
At full data every run uses the whole training set, so only the training seed varies.

Subsamples are stratified, as in the paper: by class for perpetrator, by iterative stratification for the
multi-label tasks. One subsample per (task, size, seed) is shared by all eight models, so models are compared on
the same incidents.

The grid is numbered so that one Slurm array task runs one point on a curve (one task, model and size, all five
seeds): 3 tasks x 8 models x 6 sizes = 144 points, then DeBERTa-v3 (added later) as points 144-161.
See pegasus/learning_curve.sbatch.

Each run writes OUT/<task>/<model>/<size>/seed-<k>/:
  test_predictions.csv          row number, hand codes and probabilities for each test incident (no text)
  validation_predictions.csv    the same for validation (for choosing review-flag cutoffs, issue #9)
  train_rows.json               the training subsample's row numbers
  run.json                      settings, validation score per epoch, best epoch, test scores, timing, versions;
                                written last, so a run with run.json is finished and is skipped if run again
  model/                        weights and tokenizer, only for the full-data seed-1 run (or with --keep-weights all);
                                in WEIGHTS/<task>/<model>/<size>/seed-<k>/ instead with --weights-dir WEIGHTS
No checkpoints are written: the best epoch's weights are kept in memory (common.KeepBest).

Robustness check (--validation from-budget): a real project with n coded incidents would take its validation
cases out of those n, not from 1,000 extra. With this option each run splits its own subsample 90 / 10 into
training and validation (stratified, same seed), so the run uses n coded incidents in all. Planned for ConfliBERT
on target type at 1-32 and 1-8 (points 102 and 104), five seeds: 10 runs, written to a separate --out folder.

Epoch cap (--epochs): the first full set of runs (December 2026) used the 5-epoch cap in common.TRAINING, and most
runs below full data chose epoch 5, so they were still improving when training stopped. The main runs therefore
use --epochs 20: every run trains until validation has not improved for two epochs, at least 5 and at most 20
epochs (common.TRAINING min_epochs; added after the first 20-epoch set, where 15 of the 80 smallest multi-label
runs stopped at epoch 3 while their micro F1 was still exactly 0). The 5-epoch set is kept, in its own folder,
as a comparison.

Run from models/classification-models/:
  python -m experiments.learning_curve --list                       # the 144 points
  python -m experiments.learning_curve --point 0 --out RESULTS      # one point, five seeds
  python -m experiments.learning_curve --task target-type --model conflibert --size 1-32 --seeds 1 --out RESULTS
  python -m experiments.learning_curve --point 0 --out /tmp/lc --smoke   # tiny model, few rows, CPU check
  python -m experiments.learning_curve --task action-type --model xlnet --size full --seeds 1 --out /tmp/lc --quick
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from skmultilearn.model_selection import IterativeStratification

from .common import (MODELS, SMOKE_MODEL, TASKS, TEXT, environment, free_gpu, load_split, load_task, numpy_seed,
                     prediction_table, scores, targets, train_and_predict)

SIZES = {"1-32": 1 / 32, "1-16": 1 / 16, "1-8": 1 / 8, "1-4": 1 / 4, "1-2": 1 / 2, "full": 1.0}
SEEDS = [1, 2, 3, 4, 5]
# The learning-curve tasks, named so that tasks added to common.TASKS later cannot renumber the grid
CURVE_TASKS = ["perpetrator", "action-type", "target-type"]
# The first eight models, named so that models added later cannot renumber points 0-143
CURVE_MODELS = ["bert", "conflibert", "conflibert-cont", "modernbert", "conflibert2", "roberta", "distilbert", "xlnet"]
GRID = [(task, model, size) for task in CURVE_TASKS for model in CURVE_MODELS for size in SIZES]
# DeBERTa-v3 (added December 2026): points 144-161
GRID += [(task, "deberta", size) for task in CURVE_TASKS for size in SIZES]


def stratified_part(task, df, fraction, seed):
    """Split df into a stratified part with `fraction` of its rows and the rest, drawn with `seed`."""
    t = TASKS[task]
    if t["kind"] == "single":
        return train_test_split(df, train_size=fraction, stratify=df[t["label_column"]], random_state=seed)
    with numpy_seed(seed):
        strat = IterativeStratification(n_splits=2, order=1, sample_distribution_per_fold=[fraction, 1 - fraction])
        rest_idx, part_idx = next(strat.split(df[TEXT].values, df[t["labels"]].values))
    part = df.iloc[part_idx]
    assert abs(len(part) - fraction * len(df)) < max(2, 0.02 * len(df)), "stratified part has the wrong size"
    return part, df.iloc[rest_idx]


def subsample(task, train, size, seed):
    """A stratified subsample with `size` (a fraction) of the training rows, drawn with `seed`."""
    if SIZES[size] == 1.0:
        return train
    return stratified_part(task, train, SIZES[size], seed)[0]


def run(task, model, size, seed, out, keep_weights, weights_dir=None, validation="fixed", smoke=False, quick=False,
        epochs=None, learning_rate=None):
    point = Path(task) / model / size / f"seed-{seed}"
    run_dir = Path(out) / point
    if (run_dir / "run.json").exists():
        print(f"done already, skipping: {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    df = load_task(task)
    split = load_split(task)
    train, val, test = (df.loc[split[k]] for k in ("train", "validation", "test"))
    part = subsample(task, train, size, seed)
    if validation == "from-budget":   # the run's own coded incidents supply its validation set
        val, part = stratified_part(task, part, 0.1, seed)
    settings = None
    if smoke or quick:
        part, val, test = part.head(48), val.head(32), test.head(32)
        settings = {"epochs": 2, "max_length": 64, "batch_size": 8}
    if epochs:
        settings = {**(settings or {}), "epochs": epochs}
    if learning_rate:   # the learning-rate search (experiments.lr_search); default common.TRAINING
        settings = {**(settings or {}), "learning_rate": learning_rate}
    model_id = SMOKE_MODEL if smoke else MODELS[model]
    print(f"\n=== {task} | {model} ({model_id[0]}) | size {size}: {len(part)} training incidents | seed {seed}",
          flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="lc-"))   # the Trainer needs a folder; nothing is saved in it
    try:
        out_of_memory = False
        try:
            probs, record, trainer, tokenizer = train_and_predict(task, model_id, part, val, {"test": test}, seed,
                                                                  work_dir, settings)
        except torch.OutOfMemoryError:
            out_of_memory = True   # retried below, once the failed run's memory is released
        if out_of_memory:
            free_gpu()
            print("  out of GPU memory: retrying with half-size batches, gradients added in pairs "
                  "(each update still sees the same number of incidents)", flush=True)
            settings = {**(settings or {}), "accumulation": 2}
            probs, record, trainer, tokenizer = train_and_predict(task, model_id, part, val, {"test": test}, seed,
                                                                  work_dir, settings)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    test_scores = scores(targets(test, task), probs["test"], task)
    val_scores = scores(targets(val, task), probs["validation"], task)
    prediction_table(test.index, targets(test, task), probs["test"], task).to_csv(
        run_dir / "test_predictions.csv", index=False)
    prediction_table(val.index, targets(val, task), probs["validation"], task).to_csv(
        run_dir / "validation_predictions.csv", index=False)
    (run_dir / "train_rows.json").write_text(json.dumps(sorted(int(i) for i in part.index)))

    weights = None
    if keep_weights == "all" or (keep_weights == "full-seed1" and size == "full" and seed == 1):
        weights = Path(weights_dir or out) / point / "model"
        trainer.model.save_pretrained(weights)
        tokenizer.save_pretrained(weights)

    headline = {k: v for k, v in test_scores.items() if k != "per_label"}
    info = {"task": task, "model": model, "model_id": model_id[0], "model_version": model_id[1], "size": size,
            "fraction": SIZES[size], "seed": seed, "n_train": len(part), "n_validation": len(val),
            "n_test": len(test), "validation": validation,
            "check_run": "smoke" if smoke else "quick" if quick else None,
            "weights": str(weights) if weights else None,
            **record, "validation_scores": val_scores, "test_scores": test_scores, "environment": environment()}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2))
    main_metric = "f1_weighted" if TASKS[task]["kind"] == "single" else "micro_f1"
    print(f"best epoch {record['best_epoch']} of {record['epochs_run']}; test {main_metric} "
          f"{headline[main_metric]:.4f}; {record['train_minutes']:.1f} min", flush=True)
    del trainer, tokenizer, probs
    free_gpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered points and stop")
    ap.add_argument("--point", type=int, help="run point i of the grid (all its seeds unless --seeds is given)")
    ap.add_argument("--task", choices=CURVE_TASKS)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--size", choices=list(SIZES), help="training size as a fraction: 1-32 ... 1-2, full")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--keep-weights", choices=["none", "full-seed1", "all"], default="full-seed1",
                    help="which runs save their trained weights (default: the full-data seed-1 run)")
    ap.add_argument("--weights-dir", help="folder for saved weights (default: inside --out, next to the results)")
    ap.add_argument("--validation", choices=["fixed", "from-budget"], default="fixed",
                    help="fixed: the stored validation set (default); from-budget: 10%% of the run's own subsample "
                         "(robustness check; use a separate --out)")
    ap.add_argument("--epochs", type=int,
                    help="most epochs to train (default: common.TRAINING, 5); early stopping still applies. "
                         "The main runs use 20; use a separate --out")
    ap.add_argument("--smoke", action="store_true", help=f"CPU check of the code: {SMOKE_MODEL[0]}, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true",
                    help="check that a model loads and trains: the real model, a few rows, 2 epochs")
    a = ap.parse_args()

    if a.list:
        for i, (task, model, size) in enumerate(GRID):
            print(f"{i:3d}  {task:12s} {model:12s} {size}")
        return
    if a.point is not None:
        task, model, size = GRID[a.point]
    elif a.task and a.model and a.size:
        task, model, size = a.task, a.model, a.size
    else:
        ap.error("give --point, or --task, --model and --size")
    if not a.out:
        ap.error("--out is required")
    for seed in a.seeds:
        run(task, model, size, seed, a.out, a.keep_weights, a.weights_dir, a.validation, a.smoke, a.quick,
            a.epochs)


if __name__ == "__main__":
    main()
