"""Perpetrator by 5-fold cross-validation on the rare-category folds (issue #14).

The rare-category runs (#6) gave every incident an out-of-sample action-type and target-type score from the same
five folds. These runs add perpetrator on the same folds, so all three tasks have an out-of-sample prediction for
every incident, for the audit of the RA codes (error probe, blind sample).

The folds (data/splits/cv-folds.json) are row numbers of action_type.csv. perpetrator.csv holds the same
incidents less seven, in its own row order, so each perpetrator incident is matched to its action_type.csv row by
incident number (the one incident without a number by its text). Each perpetrator incident then takes that row's
place in round k: training, validation or held out. Rows are cleaned as for the learning curves (common.load_task:
missing and duplicate rows dropped, 9,913 incidents).

Training as in the rare-category baseline: ConfliBERT (scr), the model's own loss, at least 5 and at most 20
epochs, stopping after two without improvement; the best epoch by the task's validation metric (weighted F1, as
in the paper's perpetrator runs). Seed k for round k.

Each run writes OUT/<model>/round-<k>/:
  heldout_predictions.csv      row number in perpetrator.csv, incident number, hand code, probabilities and raw
                               scores (logits) for each class (no text)
  validation_predictions.csv   the same for the round's validation incidents
  run.json                     settings, validation history, best epoch, held-out scores, timing; written last, so
                               a run with run.json is finished and is skipped if run again

Run from models/classification-models/:
  python -m experiments.perpetrator_cv --list
  python -m experiments.perpetrator_cv --point 0 --out RESULTS
  python -m experiments.perpetrator_cv --point 0 --out /tmp/pcv --smoke
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import torch

from .common import (DATA, MODELS, SMOKE_MODEL, TASKS, TEXT, environment, free_gpu, load_task, scores, targets,
                     train_and_predict)
from .cv_folds import load_folds

TASK = "perpetrator"
CV_MODELS = ["conflibert", "conflibert2"]
ROUNDS = [1, 2, 3, 4, 5]
GRID = [(model, k) for model in CV_MODELS for k in ROUNDS]   # 0-4 ConfliBERT (the planned runs); 5-9 ConfliBERT-2
SETTINGS = {"epochs": 20}   # min_epochs 5 and patience 2 from common.TRAINING; best epoch by weighted F1


def fold_rows():
    """The cleaned perpetrator data, with each incident's row in action_type.csv (the folds' row numbers)."""
    df = load_task(TASK)
    raw = pd.read_csv(DATA / TASKS[TASK]["file"])
    df["incident_number"] = raw.loc[df.index, "incident_number"].astype("Int64")
    action = pd.read_csv(DATA / "action_type.csv")
    by_number = {int(n): i for i, n in action["incident_number"].items() if pd.notna(n)}
    unnumbered = action.index[action["incident_number"].isna()]
    by_text = {action.at[i, TEXT].strip(): i for i in unnumbered}
    df["fold_row"] = [by_number[int(n)] if pd.notna(n) else by_text[text]
                      for n, text in zip(df["incident_number"], df[TEXT])]
    assert df["fold_row"].is_unique, "two perpetrator incidents matched the same action_type.csv row"
    same_text = (df[TEXT].str.strip() == action.loc[df["fold_row"], TEXT].str.strip().values).all()
    assert same_text, "a perpetrator incident's summary differs from its matched action_type.csv row"
    return df


def load_round(k):
    df = fold_rows()
    r = load_folds()["rounds"][k - 1]   # stops if action_type.csv has changed since the folds were made
    return [df[df["fold_row"].isin(set(r[name]))] for name in ("train", "validation", "heldout")]


def prediction_table(df, probs, logits):
    labels = TASKS[TASK]["labels"]
    table = pd.DataFrame({"row": df.index, "incident_number": df["incident_number"].values,
                          "true": df[TASKS[TASK]["label_column"]].values})
    for i, l in enumerate(labels):
        table[f"prob_{l}"] = probs[:, i]
    for i, l in enumerate(labels):
        table[f"logit_{l}"] = logits[:, i]
    return table


def run(model, k, out, smoke=False, quick=False):
    run_dir = Path(out) / model / f"round-{k}"
    if (run_dir / "run.json").exists():
        print(f"done already, skipping: {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    train, val, heldout = load_round(k)
    settings = dict(SETTINGS)
    if smoke or quick:
        train, val, heldout = train.head(64), val.head(32), heldout.head(32)
        settings.update({"epochs": 2, "min_epochs": 0, "max_length": 64, "batch_size": 8})
    model_id = SMOKE_MODEL if smoke else MODELS[model]
    print(f"\n=== {TASK} | {model} ({model_id[0]}) | round {k}: {len(train)} training, {len(val)} validation, "
          f"{len(heldout)} held out", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="pcv-"))
    try:
        try:
            probs, record, trainer, tokenizer = train_and_predict(
                TASK, model_id, train, val, {"heldout": heldout}, k, work_dir, settings, keep_logits=True)
        except torch.OutOfMemoryError:
            free_gpu()
            print("  out of GPU memory: retrying with half-size batches, gradients added in pairs", flush=True)
            settings["accumulation"] = 2
            probs, record, trainer, tokenizer = train_and_predict(
                TASK, model_id, train, val, {"heldout": heldout}, k, work_dir, settings, keep_logits=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    logits = record.pop("logits")
    for name, df in (("heldout", heldout), ("validation", val)):
        prediction_table(df, probs[name], logits[name]).to_csv(run_dir / f"{name}_predictions.csv", index=False)

    info = {"task": TASK, "model": model, "model_id": model_id[0], "model_version": model_id[1], "round": k,
            "seed": k, "n_train": len(train), "n_validation": len(val), "n_heldout": len(heldout),
            "check_run": "smoke" if smoke else "quick" if quick else None, **record,
            "validation_scores": scores(targets(val, TASK), probs["validation"], TASK),
            "heldout_scores": scores(targets(heldout, TASK), probs["heldout"], TASK),
            "environment": environment()}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2))
    h = info["heldout_scores"]
    print(f"best epoch {record['best_epoch']} of {record['epochs_run']}; held out: weighted F1 "
          f"{h['f1_weighted']:.4f}, macro AP {h['ap_macro']:.4f}; {record['train_minutes']:.1f} min", flush=True)
    del trainer, tokenizer, probs
    free_gpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the numbered runs and stop")
    ap.add_argument("--point", type=int, help="run number i of the grid")
    ap.add_argument("--model", choices=CV_MODELS)
    ap.add_argument("--round", type=int, choices=ROUNDS)
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--smoke", action="store_true", help=f"CPU check: {SMOKE_MODEL[0]}, a few rows, 2 epochs")
    ap.add_argument("--quick", action="store_true", help="the real model on a few rows, 2 epochs")
    a = ap.parse_args()

    if a.list:
        for i, (model, k) in enumerate(GRID):
            print(f"{i:2d}  {model:12s} round {k}")
        return
    if a.point is not None:
        model, k = GRID[a.point]
    elif a.model and a.round:
        model, k = a.model, a.round
    else:
        ap.error("give --point, or --model and --round")
    if not a.out:
        ap.error("--out is required")
    run(model, k, a.out, a.smoke, a.quick)


if __name__ == "__main__":
    main()
