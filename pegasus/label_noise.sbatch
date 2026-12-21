#!/bin/bash
# Label-noise test (#14) as a Slurm array: one array task = one run (task, training size, noise level, seed).
# 36 runs (2 tasks x 2 sizes x 3 noise levels x 3 seeds): list them with
#   python -m experiments.label_noise --list            (from models/classification-models)
#
# Run from the repo root (~/satp-classification):
#   QUICK=1 sbatch --array=0,18 --time=00:20:00 pegasus/label_noise.sbatch   # check on a few rows
#   sbatch pegasus/label_noise.sbatch                                         # all 36 runs
#
# Finished runs are skipped, so resubmitting after a failure or a timeout finishes the rest.
# Results (predictions, noise.json and run.json, no weights) go to $OUT; logs to logs/.
#
#SBATCH --job-name=satp-ln
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-35%16
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

OUT="${OUT:-$HOME/satp-results/label-noise}"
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
python -m experiments.label_noise "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
