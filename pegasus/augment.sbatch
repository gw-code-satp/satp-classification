#!/bin/bash
# Augmentation copies for the rare-category runs (#6): array task 0 = back-translation (NLLB-200), 1 = paraphrase
# (Flan-T5-large). One copy of every incident each, written to data/augmented/<method>.csv in chunks; a rerun
# continues where the last one stopped.
#
# Run from the repo root (~/satp-classification):
#   LIMIT=20 sbatch --time=00:20:00 pegasus/augment.sbatch     # check on 20 incidents (to $OUT-check)
#   sbatch pegasus/augment.sbatch                              # all 9,921 incidents, both methods
#
#SBATCH --job-name=satp-aug
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

METHODS=(backtranslation paraphrase)
METHOD=${METHODS[$SLURM_ARRAY_TASK_ID]}
ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"
OUT="${OUT:-$HOME/satp-classification/data/augmented}"

module load python3/3.12.9
source "$ENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1

echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: $METHOD ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(--method "$METHOD" --out "$OUT")
if [ -n "$LIMIT" ]; then
    ARGS=(--method "$METHOD" --out "$OUT-check" --limit "$LIMIT")
fi

cd models/classification-models
START=$(date +%s)
python -m experiments.augment "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
