#!/bin/bash
# Perpetrator by 5-fold cross-validation on the rare-category folds (#14): one array task = one round.
# 0-4: ConfliBERT (the planned runs); 5-9: ConfliBERT-2 (optional). List them with
#   python -m experiments.perpetrator_cv --list         (from models/classification-models)
#
# Run from the repo root (~/satp-classification):
#   sbatch pegasus/perpetrator_cv.sbatch                    # ConfliBERT, rounds 1-5
#
# Finished runs are skipped, so resubmitting after a failure or a timeout finishes the rest.
# Results (predictions and run.json, no weights) go to $OUT; logs to logs/.
#
#SBATCH --job-name=satp-pcv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

OUT="${OUT:-$HOME/satp-results/perpetrator-cv}"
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
python -m experiments.perpetrator_cv "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
