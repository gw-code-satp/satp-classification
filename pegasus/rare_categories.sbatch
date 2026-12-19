#!/bin/bash
# Rare categories (#6) as a Slurm array: one array task = one cross-validation round of one strategy, task and
# model. 120 runs (4 strategies x 3 tasks x 2 models x 5 rounds): list them with
#   python -m experiments.rare_categories --list        (from models/classification-models)
#
# Run from the repo root (~/satp-classification):
#   QUICK=1 sbatch --array=0,5,10,15,20,25,30,60,90 --time=00:20:00 pegasus/rare_categories.sbatch
#        # check that each model and strategy loads and trains on a few rows
#   sbatch --array=10,40,70,100 pegasus/rare_categories.sbatch
#        # a pilot: round 1 of each strategy, target-type-16, ConfliBERT (timing and sanity)
#   sbatch pegasus/rare_categories.sbatch                       # all 120 runs, at most 16 GPUs at a time
#
# Finished runs are skipped, so resubmitting the same array after a failure or a timeout finishes the rest.
# Results (small: predictions and run.json, no weights) go to $OUT; logs to logs/. No checkpoints are written.
#
# Pegasus requires a GPU type: V100 by default; add --gres=gpu:a100:1 to the sbatch command for an A100.
#
#SBATCH --job-name=satp-rc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-119%16
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

OUT="${OUT:-$HOME/satp-results/rare-categories}"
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
python -m experiments.rare_categories "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
