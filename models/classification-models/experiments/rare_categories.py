"""Rare categories (issue #6): imbalance strategies scored by 5-fold cross-validation.

Every run uses the folds in data/splits/cv-folds.json (made by experiments.cv_folds): round k trains on four
folds less its validation rows, chooses its best epoch on the validation rows, and predicts the fifth fold. Stacking
the five rounds gives one prediction per incident from a model that never saw it, so all 68 Mining Company and 60
Non-Maoist Armed Group cases are scored, not the 7 and 6 in the SSRN test set.

Tasks: action-type (7 labels); target-type-16 (9 target types + 7 civilian subtypes, the main specification);
civilian-subtypes (the 7 subtypes, trained and scored on incidents with a civilian target, the comparison).
Models: ConfliBERT (scr) and ConfliBERT-2. Training: common.TRAINING, at least 5 and at most 20 epochs, stopping
after two without improvement; best epoch by macro average precision on validation for every strategy.

Strategies that change training (one run each):
  baseline            the model's own binary cross-entropy
  focal               focal loss with a weight per label (Lin et al. 2017): alpha = sqrt(median prevalence /
                      prevalence), clamped to [0.25, 0.75]; gamma 2.5 if any label is below 1% of training
                      incidents, else 2 (the SSRN settings, utils/strategy_experiments.py)
  class-weights       binary cross-entropy with each label's positives weighted by N / P, its negatives-to-
                      positives ratio in training (the SSRN setting; the paper's methods section describes it)
  weighted-sampling   training incidents drawn with replacement, each weighted by the sum of 1 / P over its
                      labels, so incidents with rare labels are drawn more often (the SSRN setting)
Strategies that change only the decision (computed afterwards from the saved scores, no extra training):
  per-label cutoffs on the baseline; temperature scaling plus one shared cutoff on the others (#6).
Augmentation strategies (copies made once by experiments.augment, data/augmented/<method>.csv):
  backtranslation        back-translated copies (NLLB-200 through Hindi, Urdu or Bengali)
  paraphrase             Flan-T5-large paraphrases
  backtranslation-focal  back-translation plus focal loss: the SSRN combination (its augmentation trainer also
                         used focal loss), run only for target-type-16 with ConfliBERT, to test that confound
  backtranslation-filtered  back-translation with the similarity filter, run only for target-type-16 with
                         ConfliBERT: does the filter help? (In a 20-incident check it rejected 9 back-translations,
                         2 that changed the event and 7 that were fine but for mangled names.)
Copies come only from the round's training incidents and are added to training only (never validation). The SSRN
rule for how many: a label with P < 900 training cases gets min(900 - P, 500, P) copies, taken from its training
cases in random order, those with no other label first (CHANGED: the SSRN code stopped when it ran out of those,
so a label whose cases mostly carry other labels got fewer copies than the rule says). A copy keeps all its
original's labels and counts towards each of them; labels are filled rarest first. An incident is copied at most
once per round. Paraphrases must have similarity 0.85-0.98 to their original (the SSRN filter); an incident's first
of five candidates that passes is used. Back-translations are not filtered, as in SSRN (except in the
backtranslation-filtered check). Copies whose text is already in training are skipped.

The grid is numbered so that one Slurm array task runs one round: 6 strategies x 3 tasks x 2 models x 5 rounds =
180 runs, then the 5 back-translation-focal runs (180-184) and the 5 back-translation-filtered runs (185-189). Strategy is the outermost loop, so strategies added
later append new numbers without renumbering (0-119 are the first four strategies).

Each run writes OUT/<task>/<model>/<strategy>/round-<k>/:
  heldout_predictions.csv      row number, incident number, hand codes, probabilities and raw scores (logits) for
                               each held-out incident (no text)
  validation_predictions.csv   the same for the round's validation incidents (to fit temperatures and cutoffs)
  run.json                     settings, strategy parameters, validation score per epoch, best epoch, scores at
                               the 0.5 cutoff, timing and versions; written last, so a run with run.json is
                               finished and is skipped if run again

Run from models/classification-models/:
  python -m experiments.rare_categories --list
  python -m experiments.rare_categories --point 0 --out RESULTS
  python -m experiments.rare_categories --task target-type-16 --model conflibert --strategy focal --round 1 --out R
  python -m experiments.rare_categories --point 0 --out /tmp/rc --smoke    # tiny model, a few rows, CPU check
  python -m experiments.rare_categories --point 0 --out /tmp/rc --quick    # real model, a few rows
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .augment import sha1

from .common import (DATA, MODELS, SMOKE_MODEL, TASKS, TEXT, environment, free_gpu, scores, targets,
                     train_and_predict)
from .cv_folds import load_folds

STRATEGIES = ["baseline", "focal", "class-weights", "weighted-sampling", "backtranslation", "paraphrase"]
CV_TASKS = ["action-type", "target-type-16", "civilian-subtypes"]
CV_MODELS = ["conflibert", "conflibert2"]
ROUNDS = [1, 2, 3, 4, 5]
GRID = [(strategy, task, model, k) for strategy in STRATEGIES for task in CV_TASKS for model in CV_MODELS
        for k in ROUNDS]
GRID += [("backtranslation-focal", "target-type-16", "conflibert", k) for k in ROUNDS]
GRID += [("backtranslation-filtered", "target-type-16", "conflibert", k) for k in ROUNDS]
ALL_STRATEGIES = STRATEGIES + ["backtranslation-focal", "backtranslation-filtered"]
# strategy -> (copies in data/augmented/<method>*.csv, similarity filter or None)
AUGMENTED = {"backtranslation": ("backtranslation", None), "paraphrase": ("paraphrase", (0.85, 0.98)),
             "backtranslation-focal": ("backtranslation", None),
             "backtranslation-filtered": ("backtranslation", (0.85, 0.98))}
COPY_RULE = {"below": 900, "max_new": 500, "max_ratio": 1.0}
SETTINGS = {"epochs": 20, "select_on": "ap_macro"}   # min_epochs 5 and patience 2 come from common.TRAINING


# --- strategies ------------------------------------------------------------------------------------------------

def focal_loss(y_train):
    """Focal loss with a per-label alpha, as in the SSRN runs. Returns the loss function and its parameters."""
    prevalence = np.clip(y_train.mean(axis=0), 1e-6, 1 - 1e-6)
    alpha = np.clip(np.sqrt(np.median(prevalence) / prevalence), 0.25, 0.75)
    gamma = 2.5 if (prevalence < 0.01).any() else 2.0
    alpha_t = torch.tensor(alpha, dtype=torch.float32)

    def loss(logits, labels):
        a = alpha_t.to(logits.device)
        log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
        log_pt = torch.where(labels == 1, log_p, log_not_p)
        alpha_term = torch.where(labels == 1, a, 1 - a)
        return -(alpha_term * (1 - log_pt.exp()).pow(gamma) * log_pt).mean()

    return loss, {"alpha": alpha.round(4).tolist(), "gamma": gamma}


def class_weight_loss(y_train):
    """Binary cross-entropy with positives weighted by N / P per label (P = 0 counted as 1)."""
    positives = y_train.sum(axis=0)
    weight = (len(y_train) - positives) / np.maximum(positives, 1)
    w = torch.tensor(weight, dtype=torch.float32)

    def loss(logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=w.to(logits.device))

    return loss, {"pos_weight": weight.round(3).tolist()}


def sampling_weights(y_train, labels):
    """Per-incident weights: the sum of 1 / P over the incident's labels; incidents with no label get the
    smallest positive weight; scaled to mean 1. The parameters record how many of each label's incidents an
    epoch draws on average, against how many there are."""
    w = y_train @ (1 / np.maximum(y_train.sum(axis=0), 1))
    w = np.where(w > 0, w, w[w > 0].min() if (w > 0).any() else 1.0)
    w = w / w.mean()
    draws = {l: {"incidents": int(y_train[:, j].sum()), "expected_draws": round(float(w[y_train[:, j] == 1].sum()), 1)}
             for j, l in enumerate(labels)}
    return w, {"weight_min": float(w.min()), "weight_max": float(w.max()), "per_epoch": draws}


def load_copies(method):
    """All stored copies of a method (one file, or one per shard), sorted by incident row and candidate."""
    files = sorted((DATA / "augmented").glob(f"{method}*.csv"))
    if not files:
        raise SystemExit(f"no copies in data/augmented/ for {method}: run experiments.augment first.")
    copies = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values(["row", "candidate"])
    return {row: g for row, g in copies.groupby("row")}


def add_copies(train, task, method, similarity, seed):
    """The round's training incidents plus augmentation copies of some of them, by the rule in the docstring."""
    labels = TASKS[task]["labels"]
    copies = load_copies(method)
    lo, hi = similarity or (-1.0, 2.0)
    seen = set(train[TEXT].str.strip())
    copied = set()   # incidents already copied this round
    added, report = [], {}
    # Rarest labels first, so they have first claim on their incidents: each incident has one stored copy, and a
    # copy already added for another label counts towards every label it carries
    for label in sorted(labels, key=lambda l: train[l].sum()):
        positives = train[train[label] == 1]
        p = len(positives)
        want = min(COPY_RULE["below"] - p, COPY_RULE["max_new"], int(p * COPY_RULE["max_ratio"])) \
            if p < COPY_RULE["below"] else 0
        if want <= 0:
            continue
        already = sum(int(c[label]) for c in added)
        alone = positives[labels].sum(axis=1) == 1
        order = pd.concat([positives[alone].sample(frac=1, random_state=seed),
                           positives[~alone].sample(frac=1, random_state=seed)])
        got, skipped = already, 0
        for row, original in order.iterrows():
            if got >= want:
                break
            if row in copied:   # copied already for a rarer label; that copy counts in `already`
                continue
            cands = copies.get(row)
            if cands is None or (cands["source_sha1"] != sha1(str(original[TEXT]).strip())).any():
                raise SystemExit(f"data/augmented/{method}*.csv has no copy of row {row}, or one made from a "
                                 "different summary; remake the copies.")
            text = next((str(c["copy"]).strip() for _, c in cands.iterrows()
                         if lo <= c["similarity"] <= hi and str(c["copy"]).strip() not in seen), None)
            if text is None:
                skipped += 1
                continue
            new = original.copy()
            new[TEXT] = text
            added.append(new)
            seen.add(text)
            copied.add(row)
            got += 1
        report[label] = {"cases": p, "wanted": want, "copies_with_label": got, "from_other_labels": already,
                         "skipped": skipped}
    out = pd.concat([train, pd.DataFrame(added)], ignore_index=True) if added else train
    return out, {"method": method, "similarity_filter": similarity, "rule": COPY_RULE, "copies_added": len(added),
                 "per_label": report}


def strategy_args(strategy, y_train, labels):
    """Keyword arguments for common.train_and_predict, and the strategy's parameters for run.json."""
    if strategy in ("baseline", "backtranslation", "paraphrase", "backtranslation-filtered"):
        return {}, {}
    if strategy in ("focal", "backtranslation-focal"):
        loss, params = focal_loss(y_train)
        return {"loss": loss}, params
    if strategy == "class-weights":
        loss, params = class_weight_loss(y_train)
        return {"loss": loss}, params
    if strategy == "weighted-sampling":
        w, params = sampling_weights(y_train, labels)
        return {"sample_weights": w}, params
    raise ValueError(strategy)


# --- data ------------------------------------------------------------------------------------------------------

def load_round(task, k):
    """Training, validation and held-out incidents of round k, indexed by row number in the task's data file."""
    t = TASKS[task]
    df = pd.read_csv(DATA / t["file"])
    folds = load_folds()   # stops if a data file has changed since the folds were made
    r = folds["rounds"][k - 1]
    parts = [df.loc[r[name]] for name in ("train", "validation", "heldout")]
    if "rows" in t:   # the civilian-only comparison: incidents coded with a civilian target
        column, value = t["rows"]
        parts = [p[p[column] == value] for p in parts]
    return parts


def prediction_table(df, y, probs, logits, task):
    labels = TASKS[task]["labels"]
    table = pd.DataFrame({"row": df.index, "incident_number": df["incident_number"].astype("Int64").values})
    for i, l in enumerate(labels):
        table[f"true_{l}"] = y[:, i].astype(int)
    for i, l in enumerate(labels):
        table[f"prob_{l}"] = probs[:, i]
    for i, l in enumerate(labels):
        table[f"logit_{l}"] = logits[:, i]
    return table


# --- one run ---------------------------------------------------------------------------------------------------

def run(strategy, task, model, k, out, smoke=False, quick=False, keep_weights=None):
    run_dir = Path(out) / task / model / strategy / f"round-{k}"
    if (run_dir / "run.json").exists():
        print(f"done already, skipping: {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    train, val, heldout = load_round(task, k)
    settings = dict(SETTINGS)
    if smoke or quick:
        train, val, heldout = train.head(64), val.head(32), heldout.head(32)
        settings.update({"epochs": 2, "min_epochs": 0, "max_length": 64, "batch_size": 8})
    n_original = len(train)
    augmentation = None
    if strategy in AUGMENTED:   # copies are added before any loss weights are computed, as in the SSRN code
        method, similarity = AUGMENTED[strategy]
        train, augmentation = add_copies(train, task, method, similarity, seed=k)
    y_train = targets(train, task)
    extra, params = strategy_args(strategy, y_train, TASKS[task]["labels"])
    if augmentation:
        params = {**params, "augmentation": augmentation}
    model_id = SMOKE_MODEL if smoke else MODELS[model]
    seed = k   # one training seed per round, the same for every strategy and model
    print(f"\n=== {task} | {model} ({model_id[0]}) | {strategy} | round {k}: {len(train)} training, "
          f"{len(val)} validation, {len(heldout)} held out", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="rc-"))
    try:
        try:
            probs, record, trainer, tokenizer = train_and_predict(
                task, model_id, train, val, {"heldout": heldout}, seed, work_dir, settings, keep_logits=True, **extra)
        except torch.OutOfMemoryError:
            free_gpu()
            print("  out of GPU memory: retrying with half-size batches, gradients added in pairs", flush=True)
            settings["accumulation"] = 2
            probs, record, trainer, tokenizer = train_and_predict(
                task, model_id, train, val, {"heldout": heldout}, seed, work_dir, settings, keep_logits=True, **extra)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    logits = record.pop("logits")
    for name, df in (("heldout", heldout), ("validation", val)):
        prediction_table(df, targets(df, task), probs[name], logits[name], task).to_csv(
            run_dir / f"{name}_predictions.csv", index=False)

    weights = None
    if keep_weights:
        weights = Path(keep_weights) / task / model / strategy / f"round-{k}" / "model"
        trainer.model.save_pretrained(weights)
        tokenizer.save_pretrained(weights)

    info = {"task": task, "model": model, "model_id": model_id[0], "model_version": model_id[1],
            "strategy": strategy, "strategy_parameters": params, "round": k, "seed": seed,
            "n_train": n_original, "n_train_with_copies": len(train), "n_validation": len(val),
            "n_heldout": len(heldout),
            "check_run": "smoke" if smoke else "quick" if quick else None, "weights": str(weights) if weights else None,
            **record,
            "validation_scores": scores(targets(val, task), probs["validation"], task),
            "heldout_scores_at_0.5": scores(targets(heldout, task), probs["heldout"], task),
            "environment": environment()}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2))
    h = info["heldout_scores_at_0.5"]
    print(f"best epoch {record['best_epoch']} of {record['epochs_run']}; held out: macro AP {h['ap_macro']:.4f}, "
          f"micro F1 {h['micro_f1']:.4f}; {record['train_minutes']:.1f} min", flush=True)
    del trainer, tokenizer, probs
    free_gpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered runs and stop")
    ap.add_argument("--point", type=int, help="run number i of the grid")
    ap.add_argument("--strategy", choices=ALL_STRATEGIES)
    ap.add_argument("--task", choices=CV_TASKS)
    ap.add_argument("--model", choices=CV_MODELS)
    ap.add_argument("--round", type=int, choices=ROUNDS)
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--keep-weights", metavar="DIR", help="save each run's trained weights under DIR (default: none)")
    ap.add_argument("--smoke", action="store_true", help=f"CPU check: {SMOKE_MODEL[0]}, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows, 2 epochs")
    a = ap.parse_args()

    if a.list:
        for i, (strategy, task, model, k) in enumerate(GRID):
            print(f"{i:3d}  {strategy:18s} {task:18s} {model:12s} round {k}")
        return
    if a.point is not None:
        strategy, task, model, k = GRID[a.point]
    elif a.strategy and a.task and a.model and a.round:
        strategy, task, model, k = a.strategy, a.task, a.model, a.round
    else:
        ap.error("give --point, or --strategy, --task, --model and --round")
    if not a.out:
        ap.error("--out is required")
    run(strategy, task, model, k, a.out, a.smoke, a.quick, a.keep_weights)


if __name__ == "__main__":
    main()
