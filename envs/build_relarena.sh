#!/bin/bash
# Build the RelArena env exactly from its uv.lock (torch 2.13, relbench 2.1.2), then add
# the PyG sampling wheels it deliberately leaves out. Run on the aicr login node.
set -euo pipefail
source "$(dirname "$0")/../jobs/env.sh"

RELARENA_COMMIT=f3a3ab3317df459b788fed2eb6bd6c0a3c669507
TP=$CODE/third_party
mkdir -p "$TP"
[ -d "$TP/relarena" ] || git clone -q https://github.com/PriorLabs/relarena "$TP/relarena"
git -C "$TP/relarena" fetch -q && git -C "$TP/relarena" checkout -q $RELARENA_COMMIT

module load miniforge3/25.3.0-3
command -v uv >/dev/null || python -m pip install --user -q uv
export PATH=$HOME/.local/bin:$PATH
cd "$TP/relarena"
UV_PROJECT_ENVIRONMENT=$ENV_RELARENA uv sync --frozen --all-packages \
  --extra relgnn --extra graphsage --python 3.11

PY=$ENV_RELARENA/bin/python
TORCH=$($PY -c 'import torch; print(torch.__version__.split("+")[0])')
CUDA=$($PY -c 'import torch; print("cu" + torch.version.cuda.replace(".", ""))')
echo "torch=$TORCH cuda=$CUDA"
# torch 2.13 has only a pyg-lib (abi3) wheel on the PyG index, no torch-scatter; recent PyG
# does scatter natively, and the GPU sanity job checks temporal NeighborLoader works.
uv pip install --python $PY pyg-lib -f "https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html"

$PY - <<'EOF'
import importlib.metadata, torch, torch_geometric, torch_frame, relbench, pyg_lib
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch_list", torch.cuda.get_arch_list())
print("pyg", torch_geometric.__version__, "frame", torch_frame.__version__, "relbench", importlib.metadata.version("relbench"))
from relarena import discover_models; discover_models()
from relarena_core.registry import registry
print("relgnn-es registered:", registry.get("relgnn-es"))
EOF
mkdir -p "$CODE/envs/lock"
uv pip freeze --python $PY > "$CODE/envs/lock/relarena.txt"
echo "OK relarena env at $ENV_RELARENA"
