#!/bin/bash
# Learning curves (#4) as a Slurm array: one array task = one point on a curve (one task, model and training
# size), all five seeds in turn. 162 points (144 for the first eight models, 144-161 DeBERTa-v3): list them with
#   python -m experiments.learning_curve --list        (from models/classification-models)
#
# Run from the repo root (~/satp-classification):
#   sbatch pegasus/learning_curve.sbatch                          # all 144 points, at most 16 GPUs at a time
#   sbatch --array=5,53,101,143 pegasus/learning_curve.sbatch     # a pilot: chosen points only
#   QUICK=1 sbatch --array=0-143:6 --time=00:20:00 pegasus/learning_curve.sbatch
#        # check that each model loads and trains on a few rows (one point per model and task)
#   VALIDATION=from-budget sbatch --array=102,104 --time=01:00:00 pegasus/learning_curve.sbatch
#        # robustness check: ConfliBERT, target type, 1/32 and 1/8, validation taken from each run's own
#        # subsample (10 runs; results go to $OUT-from-budget, no weights kept)
#   EPOCHS=20 sbatch --time=04:00:00 pegasus/learning_curve.sbatch
#   EPOCHS=20 sbatch --array=144-161%16 --time=08:00:00 pegasus/learning_curve.sbatch
#        # DeBERTa-v3, added December 2026 (points 144-161; slower than the others, hence the longer limit)
#        # the main runs: up to 20 epochs, early stopping unchanged; results to $OUT-epochs20 and weights to
#        # $WEIGHTS-epochs20 (the 5-epoch set stays where it is). Combines with VALIDATION=from-budget.
#
# Finished runs are skipped, so resubmitting the same array after a failure or a timeout finishes the rest.
# Results (small) go to $OUT; weights of the full-data seed-1 run to $WEIGHTS; logs to logs/.
# No checkpoints are written. Collect progress with
#   python -m experiments.collect $OUT
#
# Pegasus requires a GPU type: V100 by default; add --gres=gpu:a100:1 to the sbatch command for an A100.
#
#SBATCH --job-name=satp-lc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-143%16
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

OUT="${OUT:-$HOME/satp-results/learning-curves}"
WEIGHTS="${WEIGHTS:-/CCAS/groups/ejtgrp/satp-classification/weights/learning-curves}"
ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"
EPOCH_ARGS=()
if [ -n "$EPOCHS" ]; then
    OUT="$OUT-epochs$EPOCHS"; WEIGHTS="$WEIGHTS-epochs$EPOCHS"; EPOCH_ARGS=(--epochs "$EPOCHS")
fi

module load python3/3.12.9
source "$ENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1   # print progress to the log as it happens
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmented GPU memory (XLNet ran out once)

echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(--point "$SLURM_ARRAY_TASK_ID" --out "$OUT" --weights-dir "$WEIGHTS")
if [ "$VALIDATION" = "from-budget" ]; then
    ARGS=(--point "$SLURM_ARRAY_TASK_ID" --out "$OUT-from-budget" --keep-weights none --validation from-budget)
fi
if [ -n "$QUICK" ]; then
    ARGS=(--point "$SLURM_ARRAY_TASK_ID" --out "$OUT-quick" --seeds 1 --keep-weights none --quick)
fi

cd models/classification-models
START=$(date +%s)
python -m experiments.learning_curve "${ARGS[@]}" "${EPOCH_ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
