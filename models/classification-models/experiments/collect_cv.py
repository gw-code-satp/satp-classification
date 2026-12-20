"""Score the rare-category runs (issue #6): decision rules, stacked held-out predictions, tables.

Reads OUT/<task>/<model>/<strategy>/round-<k>/{validation,heldout}_predictions.csv written by
experiments.rare_categories, applies three decision rules within each round (fitted on that round's validation
incidents only), stacks the five rounds' held-out incidents and writes:

  OUT/summary/per_label.csv   one row per task, model, strategy, decision rule, label and scoring set
  OUT/summary/overall.csv     micro and macro F1 per task, model, strategy and decision rule
  OUT/summary/cutoffs.csv     the fitted temperature and cutoffs per round (for the appendix)
  OUT/summary/scores-<task>.csv.gz  every run's held-out scores (row, truth, probability per label), for figures

Decision rules (the strategies' own rules in #6, applied to every strategy so they can also be compared):
  cutoff-0.5    a label is predicted when its probability is above 0.5
  per-label     a separate cutoff per label, the one with the best F1 on validation (grid 0.00-1.00 by 0.01;
                strategy 2 in the paper is the baseline with this rule). A label whose validation F1 is 0 at
                every cutoff keeps 0.5 (the SSRN code took 0.0 and predicted the label for every incident)
  temp-shared   temperature scaling (one temperature, fitted on validation by binary cross-entropy, kept within
                0.1-10), then one cutoff for all labels, the one with the best micro F1 on validation (grid
                0.05-0.95 by 0.05): the SSRN rule for focal loss, class weights, weighted sampling and augmentation
For target types, "no target" is switched off whenever another label is predicted, as in the learning curves.

Measures, on the stacked held-out predictions of all five rounds:
  average precision (threshold-free), pooled over rounds and as the mean and SD of the five rounds' values;
  reads to 90%: how many incidents a coder reading in order of probability reads to find 90% of a label's cases
  (pooled ranking), also as a share of the incidents scored; precision, recall and F1 at the decision rule.
The 16-label model's subtypes are scored twice: on all incidents, and on incidents coded with a civilian target
only, which is what the civilian-only comparison model is scored on.

Run from models/classification-models/:
  python -m experiments.collect_cv RESULTS            # complete sets (five rounds) only
  python -m experiments.collect_cv RESULTS --partial  # also sets with fewer rounds (checks)
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from .common import TASKS

DECISIONS = ["cutoff-0.5", "per-label", "temp-shared"]
SUBTYPES = TASKS["civilian-subtypes"]["labels"]


# --- decision rules --------------------------------------------------------------------------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_temperature(logits, y):
    """One temperature for all labels, minimising binary cross-entropy on validation; within 0.1-10."""
    def loss(log_t):
        z = logits / math.exp(log_t)
        return np.mean(np.logaddexp(0, z) - y * z)   # binary cross-entropy with logits, numerically stable
    res = minimize_scalar(loss, bounds=(math.log(0.1), math.log(10)), method="bounded")
    return float(math.exp(res.x))


def per_label_cutoffs(probs, y, grid=np.round(np.linspace(0, 1, 101), 2)):
    cut = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        f1s = [f1_score(y[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        if max(f1s) > 0:
            cut[j] = grid[int(np.argmax(f1s))]   # the lowest cutoff with the best F1, as in the SSRN code
    return cut


def shared_cutoff(probs, y, grid=np.round(np.linspace(0.05, 0.95, 19), 2)):
    f1s = [f1_score(y, probs >= t, average="micro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def apply_exclusive(pred, task):
    ex = TASKS[task].get("exclusive_label")
    if ex:
        j = TASKS[task]["labels"].index(ex)
        pred[np.delete(pred, j, axis=1).sum(axis=1) > 0, j] = 0
    return pred


def decide_round(task, val, held):
    """Probabilities and 0/1 decisions for the held-out incidents under each rule, fitted on validation."""
    labels = TASKS[task]["labels"]
    cols = lambda pre: [f"{pre}_{l}" for l in labels]
    yv = val[cols("true")].to_numpy()
    pv, ph = val[cols("prob")].to_numpy(), held[cols("prob")].to_numpy()
    lv, lh = val[cols("logit")].to_numpy(), held[cols("logit")].to_numpy()
    out, fitted = {}, {}

    out["cutoff-0.5"] = (ph, ph > 0.5)
    cut = per_label_cutoffs(pv, yv)
    out["per-label"] = (ph, ph >= cut)
    fitted["per_label_cutoffs"] = dict(zip(labels, cut.tolist()))
    temp = fit_temperature(lv, yv)
    pv_t, ph_t = sigmoid(lv / temp), sigmoid(lh / temp)
    shared = shared_cutoff(pv_t, yv)
    out["temp-shared"] = (ph_t, ph_t >= shared)
    fitted.update({"temperature": temp, "shared_cutoff": shared})
    return {k: (p, apply_exclusive(d.astype(int), task)) for k, (p, d) in out.items()}, fitted


# --- measures --------------------------------------------------------------------------------------------------

def reads_to(y, p, share=0.9):
    """Incidents read, in order of probability, until `share` of the positives are found."""
    need = math.ceil(share * y.sum())
    if need == 0:
        return None
    found = np.cumsum(y[np.argsort(-p, kind="stable")])
    return int(np.searchsorted(found, need) + 1)


def label_rows(task, y, p, d, rounds, labels, scored_on):
    rows = []
    for j, l in enumerate(labels):
        yj, pj, dj = y[:, j], p[:, j], d[:, j]
        pr, rc, f1, _ = precision_recall_fscore_support(yj, dj, average="binary", zero_division=0)
        by_round = [(average_precision_score(yj[rounds == k], pj[rounds == k]) if yj[rounds == k].any() else np.nan,
                     f1_score(yj[rounds == k], dj[rounds == k], zero_division=0)) for k in np.unique(rounds)]
        ap_r, f1_r = np.array(by_round).T
        reads = reads_to(yj, pj)
        rows.append({"label": l, "scored_on": scored_on, "n_scored": len(yj), "positives": int(yj.sum()),
                     "predicted": int(dj.sum()), "found": int((yj * dj).sum()),
                     "ap_pooled": average_precision_score(yj, pj) if yj.any() else np.nan,
                     "ap_round_mean": np.nanmean(ap_r) if (~np.isnan(ap_r)).any() else np.nan,
                     "ap_round_sd": np.nanstd(ap_r, ddof=1) if (~np.isnan(ap_r)).sum() > 1 else np.nan,
                     "reads_to_90": reads, "reads_to_90_share": reads / len(yj) if reads else np.nan,
                     "precision": pr, "recall": rc, "f1": f1,
                     "f1_round_sd": np.std(f1_r, ddof=1) if len(f1_r) > 1 else np.nan})
    return rows


# --- collect ---------------------------------------------------------------------------------------------------

def collect(out, partial=False):
    out = Path(out)
    per_label, overall, cutoffs, missing = [], [], [], []
    scores = {}   # task -> held-out scores of every run, for figures (summary/scores-<task>.csv.gz)
    for strat_dir in sorted(out.glob("*/*/*")):
        if strat_dir.parts[-3] == "summary" or not strat_dir.is_dir():
            continue
        task, model, strategy = strat_dir.parts[-3:]
        if task not in TASKS:
            continue
        done = sorted(r for r in strat_dir.glob("round-*") if (r / "run.json").exists())
        if len(done) < 5:
            missing.append(f"{task}/{model}/{strategy}: {len(done)} of 5 rounds")
            if not partial or not done:
                continue
        labels = TASKS[task]["labels"]
        stacked = {d: {"y": [], "p": [], "d": [], "round": [], "row": []} for d in DECISIONS}
        for r in done:
            k = int(r.name.split("-")[1])
            val = pd.read_csv(r / "validation_predictions.csv")
            held = pd.read_csv(r / "heldout_predictions.csv")
            keep = ["row", "incident_number"] + [f"{x}_{l}" for x in ("true", "prob") for l in labels]
            scores.setdefault(task, []).append(
                held[keep].round(4).assign(model=model, strategy=strategy, round=k))
            decided, fitted = decide_round(task, val, held)
            cutoffs.append({"task": task, "model": model, "strategy": strategy, "round": k, **fitted})
            for name, (p, d) in decided.items():
                s = stacked[name]
                s["y"].append(held[[f"true_{l}" for l in labels]].to_numpy())
                s["p"].append(p); s["d"].append(d); s["round"].append(np.full(len(held), k))
                s["row"].append(held["row"].to_numpy())
        for name, s in stacked.items():
            y, p, d = (np.vstack(s[x]) for x in ("y", "p", "d"))
            rounds, rows = np.concatenate(s["round"]), np.concatenate(s["row"])
            key = {"task": task, "model": model, "strategy": strategy, "decision": name, "rounds": len(done)}
            per_label += [{**key, **row} for row in label_rows(task, y, p, d, rounds, labels, "all")]
            if task == "target-type-16":   # the subtypes again, on civilian-coded incidents only
                civ = y[:, labels.index("civilians")] == 1
                idx = [labels.index(l) for l in SUBTYPES]
                per_label += [{**key, **row} for row in
                              label_rows(task, y[civ][:, idx], p[civ][:, idx], d[civ][:, idx], rounds[civ],
                                         SUBTYPES, "civilian incidents")]
            overall.append({**key, "n_scored": len(y),
                            "micro_f1": f1_score(y, d, average="micro", zero_division=0),
                            "macro_f1": f1_score(y, d, average="macro", zero_division=0),
                            "unique_rows": len(np.unique(rows)) == len(rows)})
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    per_label, overall = pd.DataFrame(per_label), pd.DataFrame(overall)
    per_label.to_csv(summary / "per_label.csv", index=False)
    overall.to_csv(summary / "overall.csv", index=False)
    pd.DataFrame(cutoffs).to_csv(summary / "cutoffs.csv", index=False)
    for task, parts in scores.items():   # raw scores: every cutoff (precision-recall curves) from one file
        d = pd.concat(parts, ignore_index=True)
        d = d[["model", "strategy", "round"] + [c for c in d.columns if c not in ("model", "strategy", "round")]]
        d.to_csv(summary / f"scores-{task}.csv.gz", index=False)
    return per_label, overall, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="results folder of experiments.rare_categories")
    ap.add_argument("--partial", action="store_true", help="include sets with fewer than five rounds")
    a = ap.parse_args()
    per_label, overall, missing = collect(a.out, a.partial)
    if missing:
        print("incomplete:\n  " + "\n  ".join(missing))
    if overall.empty:
        print("nothing to score yet")
        return
    pd.set_option("display.width", 200)
    print("\nOverall (stacked held-out incidents):")
    print(overall.drop(columns=["unique_rows"]).round(3).to_string(index=False))
    rare = per_label[per_label.positives < 0.08 * per_label.n_scored]
    print("\nLabels under 8% of incidents scored: average precision, reads to 90%, F1")
    print(rare.pivot_table(index=["task", "scored_on", "label"], columns=["model", "strategy", "decision"],
                           values="ap_pooled").round(2).dropna(axis=1, how="all").to_string()[:6000])
    print(f"\nwrote {Path(a.out) / 'summary'}")


if __name__ == "__main__":
    main()
