"""Learning-rate search for the learning-curve models (issue #4).

Every learning-curve run uses one learning rate, 2e-5 (common.TRAINING). Models differ in the rate they fine-tune
best at: ModernBERT's authors found higher rates best, while 2e-5 is standard for BERT, RoBERTa and DeBERTa-v3-base.
A shared rate can make a model look worse than it is, so each model's rate is chosen on validation data, and the
learning curves are rerun for any model whose chosen rate is not 2e-5.

The search: rates 1e-5, 3e-5, 5e-5 and 8e-5 (2e-5 is the existing learning-curve runs), for the nine models and
three tasks, at two training sizes (1/8 and full) and two seeds (1 and 2), each run exactly as a learning-curve run
(same subsample, validation and test sets, 20-epoch cap with early stopping; learning_curve.run), only the rate
differing. The rate is chosen per model and task by the mean validation score (the task's epoch-choosing metric:
weighted F1 for perpetrator, micro F1 otherwise) over the two sizes and two seeds. Test scores are saved, as in
every run, but play no part in the choice.

The grid is numbered so that one Slurm array task runs one (task, model, rate): both sizes, both seeds, 4 runs.
3 tasks x 9 models x 4 rates = 108 points, 432 runs.

Each run writes OUT/lr-<rate>/<task>/<model>/<size>/seed-<k>/ (as learning_curve; no weights kept).

Run from models/classification-models/:
  python -m experiments.lr_search --list
  python -m experiments.lr_search --point 0 --out RESULTS
  python -m experiments.lr_search --point 0 --out /tmp/lr --smoke
"""

import argparse
from pathlib import Path

from .learning_curve import CURVE_MODELS, CURVE_TASKS, run

RATES = [1e-5, 3e-5, 5e-5, 8e-5]
SEARCH_MODELS = CURVE_MODELS + ["deberta"]
SEARCH_SIZES = ["1-8", "full"]
SEARCH_SEEDS = [1, 2]
EPOCHS = 20
GRID = [(task, model, rate) for task in CURVE_TASKS for model in SEARCH_MODELS for rate in RATES]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered points and stop")
    ap.add_argument("--point", type=int, help="run point i of the grid (both sizes, both seeds)")
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--smoke", action="store_true", help="CPU check: tiny model, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows")
    a = ap.parse_args()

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
