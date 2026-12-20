# Analysis

Scripts and results behind the paper's figures and tables.

```
R/          one script per figure or table: functions that take results and return a ggplot
results/    what the scripts read: the SSRN-version results, and rare-categories/ for the #6 reruns
figures.qmd sandbox: candidate versions of each figure, side by side
```

The paper (`../paper/satp-classification.qmd`) sources the same scripts, so a figure chosen here is the figure in
the paper. Render the sandbox with `quarto render figures.qmd` from this folder; the HTML is not committed.

`results/rare-categories/` is copied from the `summary/` folder that
`models/classification-models/experiments/collect_cv.py` writes for the cross-validation runs (on Pegasus,
`~/satp-results/rare-categories`): `per_label.csv`, `overall.csv` and `cutoffs.csv`, and `scores-<task>.csv.gz` with
every run's held-out scores, for precision-recall curves.
