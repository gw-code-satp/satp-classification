"""Practitioner's budget (issue #11): with n coded incidents and no others, how should a project spend them?

The learning curves (#4) train on n incidents but choose the epoch on a fixed validation set of about 1,000 more,
which a real project would not have. Here each run has only its n coded incidents (the #4 subsample for that
size and seed, so the same incidents as learning-curve run k) and spends them one of these ways:

  split-90   90% training, 10% validation; early stopping and the best epoch on the 10% (as #4's from-budget check)
  split-70   70 / 30
  split-60   60 / 40
  cv5        five-fold cross-validation on the n incidents: each fold trains on four fifths for 20 epochs and
             scores the fifth after every epoch; the epoch with the best mean score across folds is chosen; then
             one model is trained on all n for 20 epochs, and its predictions after the chosen epoch are used
  fixed-E    no validation: all n for E epochs. Read off the same all-n training as cv5, which predicts the test
             set after every epoch, so every E from 1 to 20 is available without more training

Splits and folds are stratified as in #4 (iterative stratification for the multi-label tasks, by class for
perpetrator), with the run's seed. Training settings are #4's (common.TRAINING; up to 20 epochs; early stopping
after two epochs without improvement, never before epoch 5, for the splits). Every run is scored on the task's fixed
test set from #4, which no run sees, and saves its test predictions, so the paths of #9 and any corrected codes
from #14 can re-score them without retraining. Each run also records the project's own estimate of its accuracy
(its validation score, or the cross-validation mean), to set against the test score.

Grid (one Slurm array task per point; each point runs all four ways in turn, nine trainings): ConfliBERT on target
type and action type at 1/32, 1/16 and 1/8 (about 250, 500 and 1,000 incidents), seeds 1-5 (points 0-29); RoBERTa
at 1/32 and 1/8 as a check (points 30-49).

Each point writes OUT/<task>/<model>/<budget>/seed-<k>/<way>/:
  test_predictions.csv          row, hand codes, probabilities for each test incident (no text)
  validation_predictions.csv    the splits only: the same for the run's own validation incidents
  test_by_epoch.npz             cv5 only: the all-n model's test probabilities after every epoch (epochs x
                                incidents x labels) and the test rows; fixed-E is read from this
  run.json                      settings, sizes, chosen epoch, own estimate, test scores (cv5: the folds'
                                validation curves and the test score after every epoch); written last, so a way with
                                run.json is finished and is skipped if run again

Run from models/classification-models/:
  python -m experiments.budget --list
  python -m experiments.budget --point 0 --out RESULTS
  python -m experiments.budget --point 0 --out /tmp/b --smoke
  python -m experiments.budget --collect RESULTS    # RESULTS/summary/runs.csv and cv5_test_by_epoch.csv
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from skmultilearn.model_selection import IterativeStratification

from .common import (MODELS, SMOKE_MODEL, TASKS, TEXT, environment, free_gpu, load_split, load_task, numpy_seed,
                     prediction_table, scores, targets, train_and_predict)
from .learning_curve import SIZES, stratified_part, subsample

BUDGET_TASKS = ["target-type", "action-type"]
BUDGETS = ["1-32", "1-16", "1-8"]
SEEDS = [1, 2, 3, 4, 5]
SPLITS = {"split-90": 0.10, "split-70": 0.30, "split-60": 0.40}   # way -> validation share
WAYS = list(SPLITS) + ["cv5"]
N_FOLDS = 5
EPOCHS = 20
GRID = [(task, "conflibert", b, k) for task in BUDGET_TASKS for b in BUDGETS for k in SEEDS]
GRID += [(task, "roberta", b, k) for task in BUDGET_TASKS for b in ["1-32", "1-8"] for k in SEEDS]


def folds(task, coded, seed):
    """Fold number (0..4) for each coded incident, stratified as the subsamples are."""
    t = TASKS[task]
    if t["kind"] == "single":
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        parts = skf.split(coded, coded[t["label_column"]])
    else:
        with numpy_seed(seed):
            parts = list(IterativeStratification(n_splits=N_FOLDS, order=1).split(
                coded[TEXT].values, coded[t["labels"]].values))
    fold = np.empty(len(coded), dtype=int)
    for k, (_, held) in enumerate(parts):
        fold[held] = k
    return fold


def train(task, model_id, train_df, val_df, predict, seed, settings, **kw):
    """common.train_and_predict in a temporary folder, retried with half-size batches if the GPU runs out of
    memory."""
    work_dir = Path(tempfile.mkdtemp(prefix="bud-"))
    try:
        try:
            return train_and_predict(task, model_id, train_df, val_df, predict, seed, work_dir, settings, **kw)
        except torch.OutOfMemoryError:
            free_gpu()
            print("  out of GPU memory: retrying with half-size batches, gradients added in pairs", flush=True)
            return train_and_predict(task, model_id, train_df, val_df, predict, seed, work_dir,
                                     {**settings, "accumulation": 2}, **kw)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def headline(sc):
    return {k: v for k, v in sc.items() if k != "per_label"}


def run_split(way, task, model_id, coded, test, seed, settings, run_dir, base):
    val, part = stratified_part(task, coded, SPLITS[way], seed)
    probs, record, trainer, tokenizer = train(task, model_id, part, val, {"test": test}, seed, settings)
    metric = TASKS[task]["select_on"]
    prediction_table(test.index, targets(test, task), probs["test"], task).to_csv(
        run_dir / "test_predictions.csv", index=False)
    prediction_table(val.index, targets(val, task), probs["validation"], task).to_csv(
        run_dir / "validation_predictions.csv", index=False)
    own = scores(targets(val, task), probs["validation"], task)
    test_scores = scores(targets(test, task), probs["test"], task)
    info = {**base, "way": way, "n_train": len(part), "n_validation": len(val), **record,
            "chosen_epoch": record["best_epoch"], "own_estimate": {"metric": metric, "value": own[metric]},
            "validation_scores": own, "test_scores": test_scores, "environment": environment()}
    del trainer, tokenizer
    return info


def run_cv5(task, model_id, coded, test, seed, settings, run_dir, base):
    metric = TASKS[task]["select_on"]
    fold = folds(task, coded, seed)
    fold_settings = {**settings, "patience": 0, "min_epochs": 0}   # every fold trains all its epochs
    curves = []
    for k in range(N_FOLDS):
        tr, va = coded[fold != k], coded[fold == k]
        print(f"  fold {k + 1}: {len(tr)} training, {len(va)} validation", flush=True)
        _, record, trainer, tokenizer = train(task, model_id, tr, va, {}, seed, fold_settings)
        curves.append([h[metric] for h in record["validation_history"]])
        del trainer, tokenizer
        free_gpu()
    n_epochs = min(len(c) for c in curves)
    mean_curve = np.mean([c[:n_epochs] for c in curves], axis=0)
    chosen = int(np.argmax(mean_curve)) + 1   # the earliest epoch with the best mean score

    print(f"  all {len(coded)} coded incidents, {settings['epochs']} epochs; cross-validation chose epoch {chosen}",
          flush=True)
    _, record, trainer, tokenizer = train(task, model_id, coded, None, {}, seed, settings, epoch_predict={"test": test})
    by_epoch = record.pop("per_epoch")["test"]   # epochs x incidents x labels
    np.savez_compressed(run_dir / "test_by_epoch.npz", probs=by_epoch.astype(np.float32),
                        rows=np.asarray(test.index, dtype=np.int64))
    y = targets(test, task)
    prediction_table(test.index, y, by_epoch[chosen - 1], task).to_csv(run_dir / "test_predictions.csv", index=False)
    every_epoch = [headline(scores(y, by_epoch[e], task)) for e in range(len(by_epoch))]
    info = {**base, "way": "cv5", "n_train": len(coded), "n_folds": N_FOLDS,
            "fold_sizes": [int((fold == k).sum()) for k in range(N_FOLDS)], **record,
            "fold_validation_curves": curves, "mean_validation_curve": mean_curve.round(6).tolist(),
            "chosen_epoch": chosen, "own_estimate": {"metric": metric, "value": float(mean_curve[chosen - 1])},
            "test_scores": scores(y, by_epoch[chosen - 1], task), "test_scores_by_epoch": every_epoch,
            "environment": environment()}
    del trainer, tokenizer
    return info


def run(task, model, budget, seed, out, smoke=False, quick=False, ways=WAYS):
    point = Path(out) / task / model / budget / f"seed-{seed}"
    df = load_task(task)
    split = load_split(task)
    pool, test = df.loc[split["train"]], df.loc[split["test"]]
    coded = subsample(task, pool, budget, seed)   # learning-curve run `seed`'s training incidents
    settings = {"epochs": EPOCHS}
    if smoke or quick:
        coded, test = coded.head(80), test.head(32)
        settings.update({"epochs": 2, "min_epochs": 0, "max_length": 64, "batch_size": 8})
    model_id = SMOKE_MODEL if smoke else MODELS[model]
    base = {"task": task, "model": model, "model_id": model_id[0], "model_version": model_id[1], "budget": budget,
            "fraction": SIZES[budget], "seed": seed, "n_coded": len(coded), "n_test": len(test),
            "check_run": "smoke" if smoke else "quick" if quick else None}
    for way in ways:
        run_dir = point / way
        if (run_dir / "run.json").exists():
            print(f"done already, skipping: {run_dir}")
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {task} | {model} | budget {budget}: {len(coded)} coded incidents | seed {seed} | {way}",
              flush=True)
        if way == "cv5":
            info = run_cv5(task, model_id, coded, test, seed, settings, run_dir, base)
        else:
            info = run_split(way, task, model_id, coded, test, seed, settings, run_dir, base)
        (run_dir / "run.json").write_text(json.dumps(info, indent=2))
        metric = "f1_weighted" if TASKS[task]["kind"] == "single" else "micro_f1"
        print(f"chosen epoch {info['chosen_epoch']}; own estimate {info['own_estimate']['value']:.4f}; test "
              f"{metric} {info['test_scores'][metric]:.4f}, macro AP {info['test_scores']['ap_macro']:.4f}",
              flush=True)
        free_gpu()


def collect(out):
    """One row per run (task, model, budget, seed, way) and, for cv5, the final model's test scores at every epoch."""
    import pandas as pd
    runs, epochs = [], []
    for f in sorted(Path(out).glob("*/*/*/seed-*/*/run.json")):
        r = json.loads(f.read_text())
        if r.get("check_run"):
            continue
        row = {k: r.get(k) for k in ("task", "model", "budget", "fraction", "seed", "way", "n_coded", "n_train",
                                     "n_validation", "n_test", "chosen_epoch", "epochs_run", "train_minutes")}
        row["estimate_metric"], row["own_estimate"] = r["own_estimate"]["metric"], r["own_estimate"]["value"]
        s = r["test_scores"]
        row.update({k: v for k, v in s.items() if k != "per_label"})
        for label, m in s["per_label"].items():
            row[f"f1_{label}"], row[f"ap_{label}"] = m["f1-score"], m["average_precision"]
        row["code_commit"] = r["environment"]["code_commit"]
        runs.append(row)
        for e, sc in enumerate(r.get("test_scores_by_epoch") or [], start=1):
            epochs.append({k: r[k] for k in ("task", "model", "budget", "seed", "way")} | {"epoch": e} | sc)
    summary = Path(out) / "summary"
    summary.mkdir(exist_ok=True)
    pd.DataFrame(runs).to_csv(summary / "runs.csv", index=False)
    pd.DataFrame(epochs).to_csv(summary / "cv5_test_by_epoch.csv", index=False)
    print(f"{len(runs)} of {len(GRID) * len(WAYS)} runs found; wrote {summary}/runs.csv and cv5_test_by_epoch.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered points and stop")
    ap.add_argument("--point", type=int, help="run point i of the grid (all four ways)")
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--budget", choices=BUDGETS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS)
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--smoke", action="store_true", help=f"CPU check: {SMOKE_MODEL[0]}, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows, 2 epochs")
    ap.add_argument("--collect", metavar="OUT", help="gather finished runs in OUT into OUT/summary/ and stop")
    a = ap.parse_args()

    if a.collect:
        collect(a.collect)
        return

    if a.list:
        for i, (task, model, budget, seed) in enumerate(GRID):
            print(f"{i:2d}  {task:12s} {model:12s} {budget:5s} seed {seed}")
        return
    if a.point is not None:
        task, model, budget, seed = GRID[a.point]
    elif a.task and a.model and a.budget and a.seed:
        task, model, budget, seed = a.task, a.model, a.budget, a.seed
    else:
        ap.error("give --point, or --task, --model, --budget and --seed")
    if not a.out:
        ap.error("--out is required")
    run(task, model, budget, seed, a.out, a.smoke, a.quick, a.ways)


if __name__ == "__main__":
    main()
