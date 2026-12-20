# Analysis

Scripts and results behind the paper's figures and tables.

```
R/          one script per figure or table: functions that take results and return a ggplot
results/    what the scripts read: the SSRN-version results, and rare-categories/ for the #6 reruns
figures.qmd sandbox: candidate versions of each figure, side by side
error-probe/ the RA-code audit (#14): a sample of incidents for review, and the verdicts
```

The paper (`../paper/satp-classification.qmd`) sources the same scripts, so a figure chosen here is the figure in
the paper. Render the sandbox with `quarto render figures.qmd` from this folder; the HTML is not committed.

`results/rare-categories/` is copied from the `summary/` folder that
`models/classification-models/experiments/collect_cv.py` writes for the cross-validation runs (on Pegasus,
`~/satp-results/rare-categories`): `per_label.csv`, `overall.csv` and `cutoffs.csv`, and `scores-<task>.csv.gz` with
every run's held-out scores, for precision-recall curves.

`error-probe/error_probe_sample.xlsx` is drawn by `R/error_probe_sample.R` (run from the repository root; fixed
seed, so it redraws the same incidents) from `results/rare-categories/scores-*.csv.gz`: confident disagreements
between the baseline ConfliBERT's out-of-fold predictions and the RA codes, plus agreements as a control. It is
committed once the review is done, with the verdicts.
