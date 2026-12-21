# Analysis

Scripts and results behind the paper's figures and tables.

```
R/          one script per figure or table: functions that take results and return a ggplot
results/    what the scripts read: the SSRN-version results, and tables from the reruns (rare-categories/,
            learning-curves/, lr-search/, budget/)
figures.qmd sandbox: candidate versions of each figure, side by side
error-probe/ the RA-code audit (#14): a sample of incidents for review, and the verdicts
```

The paper (`../paper/satp-classification.qmd`) sources the same scripts, so a figure chosen here is the figure in
the paper. Render the sandbox with `quarto render figures.qmd` from this folder; the HTML is not committed.

`results/rare-categories/` is copied from the `summary/` folder that
`models/classification-models/experiments/collect_cv.py` writes for the cross-validation runs (on Pegasus,
`~/satp-results/rare-categories`): `per_label.csv`, `overall.csv` and `cutoffs.csv`, and `scores-<task>.csv.gz` with
every run's held-out scores, for precision-recall curves.

The other result folders are tables written by the experiment scripts (in `models/classification-models/experiments/`,
run from `models/classification-models/`) from the raw runs on Pegasus (`~/satp-results/`):

- `results/learning-curves/runs.csv`: one row per learning-curve run (#4; 9 models, 3 tasks, 6 sizes, 5 seeds = 810
  runs, from `learning-curves-epochs20`), with settings, best epoch, timing, validation scores (`val_`), test scores
  and each label's test F1 and average precision. `python -m experiments.collect RESULTS`.
- `results/lr-search/`: the learning-rate search (#4). `runs.csv` has one row per run (rates 1e-5 to 8e-5, plus the
  matching 2e-5 learning-curve runs; sizes 1/8 and full; seeds 1 and 2); `chosen.csv` has the rate with the best
  mean validation score per task, model and size, with test scores at that rate and at 2e-5.
  `python -m experiments.lr_search --collect RESULTS --baseline CURVES`.
- `results/budget/`: the practitioner's-budget runs (#11). `runs.csv` has one row per run (task, model, coded sample,
  seed and way of using it: 90/10, 70/30 or 60/40 split, or 5-fold cross-validation), with the epoch chosen, the run's
  own estimate of its accuracy and its test scores; `cv5_test_by_epoch.csv` has the cross-validation final model's
  test scores after every epoch. `python -m experiments.budget --collect RESULTS`.

`error-probe/error_probe_sample.xlsx` is drawn by `R/error_probe_sample.R` (run from the repository root; fixed
seed, so it redraws the same incidents) from `results/rare-categories/scores-*.csv.gz`: confident disagreements
between the baseline ConfliBERT's out-of-fold predictions and the RA codes, plus agreements as a control. It is
committed once the review is done, with the verdicts.
