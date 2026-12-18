#!/bin/bash
# One-time setup of the Python environment for this repo on Pegasus (GW HPC).
#
# Builds a virtual environment for the x86_64 GPU nodes (partition "gpu": V100 and A100). Run it on a
# login node, which is x86_64 too; installing needs no GPU:
#
#   bash pegasus/setup_env.sh
#
# The GH200 superChip nodes are aarch64 and need their own environment; we don't use them, since the
# encoders here are small and the gpu partition has far more GPUs.
#
# torch comes from PyTorch's CUDA 12.6 index because the default builds (CUDA 13) leave out the V100
# (sm_70). Safe to re-run: reuses the environment and skips what is installed.

set -eo pipefail

ENV_DIR="${ENV_DIR:-$HOME/envs/satp-classification}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

module load python3/3.12.9

if [ ! -d "$ENV_DIR" ]; then
    echo "=== Creating $ENV_DIR ==="
    python3 -m venv "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
pip install -q --upgrade pip

echo "=== Installing torch (CUDA 12.6 build) ==="
pip install -q torch --index-url https://download.pytorch.org/whl/cu126

echo "=== Installing pegasus/requirements.txt ==="
pip install -q -r "$REPO/pegasus/requirements.txt"

echo "=== Verifying ==="
python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("GPU architectures:", torch._C._cuda_getArchFlags())
print("transformers", transformers.__version__)
assert "sm_70" in torch._C._cuda_getArchFlags(), "this torch build can't run on the V100s"
EOF

echo "=== Done. Activate with: module load python3/3.12.9; source $ENV_DIR/bin/activate ==="
