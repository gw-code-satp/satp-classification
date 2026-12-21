"""Learning-rate search for the learning-curve models (issue #4).

Every learning-curve run uses one learning rate, 2e-5 (common.TRAINING). Models differ in the rate they fine-tune
best at: ModernBERT's authors found higher rates best, while 2e-5 is standard for BERT, RoBERTa and DeBERTa-v3-base.
A shared rate can make a model look worse than it is, so this search measures how much the rate matters.

The search: rates 1e-5, 3e-5, 5e-5 and 8e-5 (2e-5 is the existing learning-curve runs), for the nine models and
three tasks, at two training sizes (1/8 and full) and two seeds (1 and 2), each run exactly as a learning-curve run
(same subsample, validation and test sets, 20-epoch cap with early stopping; learning_curve.run), only the rate
differing. The best rate is chosen by the mean validation score (the task's epoch-choosing metric: weighted F1 for
perpetrator, micro F1 otherwise) over the two seeds, per model, task and size, and also over both sizes together.
Test scores play no part in the choice.

Outcome (21 December 2026): the rate changes full-data test scores by at most 0.6 points; at 1/8, ConfliBERT-cont,
ConfliBERT-2 and ModernBERT gain 2-4.5 points from a higher rate. The learning curves keep the shared rate, and the
search is reported in an appendix table (see issue #4).

The grid is numbered so that one Slurm array task runs one (task, model, rate): both sizes, both seeds, 4 runs.
3 tasks x 9 models x 4 rates = 108 points, 432 runs.

Each run writes OUT/lr-<rate>/<task>/<model>/<size>/seed-<k>/ (as learning_curve; no weights kept).
--collect OUT --baseline CURVES writes OUT/summary/runs.csv (one row per run, the 2e-5 runs taken from the
learning-curve folder CURVES) and OUT/summary/chosen.csv (the best rate per task, model and size, with its mean
validation and test scores and those at 2e-5).

Run from models/classification-models/:
  python -m experiments.lr_search --list
  python -m experiments.lr_search --point 0 --out RESULTS
  python -m experiments.lr_search --point 0 --out /tmp/lr --smoke
  python -m experiments.lr_search --collect RESULTS --baseline CURVES
"""

import argparse
from pathlib import Path

import pandas as pd

from .collect import rows
from .learning_curve import CURVE_MODELS, CURVE_TASKS, run

RATES = [1e-5, 3e-5, 5e-5, 8e-5]
SEARCH_MODELS = CURVE_MODELS + ["deberta"]
SEARCH_SIZES = ["1-8", "full"]
SEARCH_SEEDS = [1, 2]
EPOCHS = 20
GRID = [(task, model, rate) for task in CURVE_TASKS for model in SEARCH_MODELS for rate in RATES]


def collect(out, baseline):
    """Gather the search runs and the matching 2e-5 learning-curve runs; choose the best rate on validation."""
    runs = pd.concat([pd.DataFrame(list(rows(d))) for d in sorted(Path(out).glob("lr-*"))]
                     + [pd.DataFrame(list(rows(baseline)))], ignore_index=True)
    runs = runs[runs["size"].isin(SEARCH_SIZES) & runs["seed"].isin(SEARCH_SEEDS)
                & runs["model"].isin(SEARCH_MODELS)].copy()
    metric = runs["task"].map(lambda t: "f1_weighted" if t == "perpetrator" else "micro_f1")
    runs["val_metric"] = [r[f"val_{m}"] for (_, r), m in zip(runs.iterrows(), metric)]
    runs["test_metric"] = [r[m] for (_, r), m in zip(runs.iterrows(), metric)]
    runs["metric"] = metric
    expected = len(CURVE_TASKS) * len(SEARCH_MODELS) * (len(RATES) + 1) * len(SEARCH_SIZES) * len(SEARCH_SEEDS)
    print(f"{len(runs)} of {expected} runs found")

    means = (runs.groupby(["task", "model", "size", "learning_rate", "metric"])
             .agg(val=("val_metric", "mean"), test=("test_metric", "mean"), n=("seed", "size")).reset_index())
    chosen = []
    for (task, model, size), g in means.groupby(["task", "model", "size"]):
        best, base = g.loc[g["val"].idxmax()], g[g["learning_rate"] == 2e-5].iloc[0]
        pooled = means[(means.task == task) & (means.model == model)].groupby("learning_rate")["val"].mean()
        chosen.append({"task": task, "model": model, "size": size, "metric": best["metric"],
                       "best_rate": best["learning_rate"], "val_best": best["val"], "test_best": best["test"],
                       "val_2e-5": base["val"], "test_2e-5": base["test"], "test_gain": best["test"] - base["test"],
                       "best_rate_both_sizes": pooled.idxmax(), "seeds": int(best["n"])})
    summary = Path(out) / "summary"
    summary.mkdir(exist_ok=True)
    runs.to_csv(summary / "runs.csv", index=False)
    pd.DataFrame(chosen).to_csv(summary / "chosen.csv", index=False, float_format="%.6g")
    print(f"wrote {summary / 'runs.csv'} and {summary / 'chosen.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered points and stop")
    ap.add_argument("--point", type=int, help="run point i of the grid (both sizes, both seeds)")
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--smoke", action="store_true", help="CPU check: tiny model, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows")
    ap.add_argument("--collect", metavar="OUT", help="gather finished runs in OUT into OUT/summary/ and stop")
    ap.add_argument("--baseline", metavar="CURVES", help="with --collect: the learning-curve results folder (2e-5)")
    a = ap.parse_args()

    if a.collect:
        if not a.baseline:
            ap.error("--collect needs --baseline")
        collect(a.collect, a.baseline)
        return

    if a.list:
        for i, (task, model, rate) in enumerate(GRID):
            print(f"{i:3d}  {task:12s} {model:16s} {rate:g}")
        return
    if a.point is None or not a.out:
        ap.error("give --point and --out")
    task, model, rate = GRID[a.point]
    out = Path(a.out) / f"lr-{rate:g}"
    for size in SEARCH_SIZES:
        for seed in SEARCH_SEEDS:
            run(task, model, size, seed, out, keep_weights="none", smoke=a.smoke, quick=a.quick,
                epochs=None if (a.smoke or a.quick) else EPOCHS, learning_rate=rate)


if __name__ == "__main__":
    main()
