#!/bin/bash
# Augmentation copies for the rare-category runs (#6): array task 0 = back-translation (NLLB-200, one copy of every
# incident); 1-3 = paraphrase (Flan-T5-large, five candidates per incident), split into three shares of the
# incidents. Written to data/augmented/ in chunks; a rerun continues where the last one stopped.
#
# Run from the repo root (~/satp-classification):
#   LIMIT=20 sbatch --time=00:20:00 pegasus/augment.sbatch     # check on 20 incidents (to $OUT-check2)
#   sbatch pegasus/augment.sbatch                              # all 9,921 incidents, both methods
#
#SBATCH --job-name=satp-aug
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail

if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
    METHOD=backtranslation; SHARD_ARGS=()
else
    METHOD=paraphrase; SHARD_ARGS=(--shard $((SLURM_ARRAY_TASK_ID - 1)) --shards 3)
fi
ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"
OUT="${OUT:-$HOME/satp-classification/data/augmented}"

module load python3/3.12.9
source "$ENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmented GPU memory

echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: $METHOD ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(--method "$METHOD" --out "$OUT" "${SHARD_ARGS[@]}")
if [ -n "$LIMIT" ]; then
    ARGS=(--method "$METHOD" --out "$OUT-check2" --limit "$LIMIT" "${SHARD_ARGS[@]}")
fi

cd models/classification-models
START=$(date +%s)
python -m experiments.augment "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
