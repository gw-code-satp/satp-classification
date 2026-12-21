#!/bin/bash
# Learning-rate search (#4) as a Slurm array: one array task = one (task, model, rate), its 4 runs (sizes 1/8 and
# full, seeds 1 and 2) in turn. 108 points: list them with
#   python -m experiments.lr_search --list               (from models/classification-models)
#
# Run from the repo root (~/satp-classification), from a login shell (bash -l), or jobs lack `module`:
#   QUICK=1 sbatch --array=12,104 --time=00:30:00 pegasus/lr_search.sbatch   # check on a few rows
#   sbatch pegasus/lr_search.sbatch                                          # all 108 points, 432 runs
#
# Finished runs are skipped, so resubmitting after a failure or a timeout finishes the rest.
# Results (predictions and run.json, no weights) go to $OUT/lr-<rate>/; logs to logs/.
#
#SBATCH --job-name=satp-lr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-107%16
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

OUT="${OUT:-$HOME/satp-results/lr-search}"
ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"

module load python3/3.12.9
source "$ENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1   # print progress to the log as it happens
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmented GPU memory

echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(--point "$SLURM_ARRAY_TASK_ID" --out "$OUT")
if [ -n "$QUICK" ]; then
    ARGS=(--point "$SLURM_ARRAY_TASK_ID" --out "$OUT-quick" --quick)
fi

cd models/classification-models
START=$(date +%s)
python -m experiments.lr_search "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
