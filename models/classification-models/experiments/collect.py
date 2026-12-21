"""Gather finished runs into one table: one row per run, with its settings, best epoch, timing, the headline test
scores (validation scores prefixed val_) and each label's test F1 and average precision.

Run from models/classification-models/:
  python -m experiments.collect RESULTS                  # writes RESULTS/runs.csv and prints a progress count
  python -m experiments.collect RESULTS --out runs.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .learning_curve import GRID, SEEDS


def rows(results):
    for f in sorted(Path(results).glob("*/*/*/seed-*/run.json")):
        r = json.loads(f.read_text())
        if r.get("check_run"):
            continue
        row = {k: r[k] for k in ("task", "model", "size", "fraction", "seed", "n_train", "best_epoch", "epochs_run",
                                 "train_minutes")}
        row["learning_rate"] = r["settings"].get("learning_rate")
        row["gpu"] = r["environment"]["gpu"]
        row["train_gpu_kwh"] = r.get("train_gpu_kwh")
        row["peak_gpu_memory_gb"] = r.get("peak_gpu_memory_gb")
        test_speed = r.get("prediction", {}).get("test", {})
        row["test_incidents_per_second"] = test_speed.get("incidents_per_second")
        row["test_gpu_kwh"] = test_speed.get("gpu_kwh")
        row["code_commit"] = r["environment"]["code_commit"]
        row.update({f"val_{k}": v for k, v in r["validation_scores"].items() if k != "per_label"})
        s = r["test_scores"]
        row.update({k: v for k, v in s.items() if k != "per_label"})
        for label, m in s["per_label"].items():
            row[f"f1_{label}"] = m["f1-score"]
            row[f"ap_{label}"] = m["average_precision"]
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", help="the --out folder of learning_curve.py")
    ap.add_argument("--out", help="CSV to write (default: RESULTS/runs.csv)")
    a = ap.parse_args()
    table = pd.DataFrame(list(rows(a.results)))
    out = Path(a.out or Path(a.results) / "runs.csv")
    table.to_csv(out, index=False)
    print(f"{len(table)} of {len(GRID) * len(SEEDS)} runs finished; wrote {out}")
    if len(table):
        print(table.groupby("task")["train_minutes"].describe()[["count", "mean", "max"]].round(1))


if __name__ == "__main__":
    main()
