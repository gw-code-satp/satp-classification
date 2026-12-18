#!/bin/bash
# Train one production classifier (ConfliBERT, the paper's settings and test sets) on a GPU in the x86_64
# gpu partition. Used to time a full run before the reruns (#3).
#
# Pegasus requires a GPU type. The default is a V100 (most of Pegasus's GPUs); for an A100, add
# --gres=gpu:a100:1 to the sbatch command, which overrides the line below.
#
#   TASK=target-type sbatch pegasus/train_production.sbatch
#   TASK=perpetrator EPOCHS=2 sbatch pegasus/train_production.sbatch
#   TASK=target-type sbatch --gres=gpu:a100:1 pegasus/train_production.sbatch           # on an A100
#   SMOKE=1 TASK=perpetrator sbatch --time=00:10:00 pegasus/train_production.sbatch   # tiny model, few rows
#
# Run from the repo root (~/satp-classification). Outputs go to $OUT/<task>-<epochs>ep/; logs to logs/.
# A short --time helps the job start sooner: Slurm fits short jobs into gaps while it holds nodes for
# bigger ones.
#
#SBATCH --job-name=satp-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

TASK="${TASK:?Set TASK=perpetrator, action-type or target-type}"
EPOCHS="${EPOCHS:-5}"
PATIENCE="${PATIENCE:-2}"
OUT="${OUT:-$HOME/satp-results/production}"
ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"

module load python3/3.12.9
source "$ENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

echo "=== $(date '+%F %T') on $(hostname), job $SLURM_JOB_ID ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

ARGS=(--task "$TASK" --out "$OUT" --epochs "$EPOCHS" --patience "$PATIENCE")
[ -n "$SMOKE" ] && ARGS+=(--smoke)

cd models/classification-models
START=$(date +%s)
python train_production.py "${ARGS[@]}"
echo "=== Done in $(( ($(date +%s) - START) / 60 )) min ($(date '+%F %T')) ==="
