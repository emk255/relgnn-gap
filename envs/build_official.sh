#!/bin/bash
# Build the official-RelGNN envs: the README's stack (py3.10, pytorch-frame 0.2.3,
# sentence-transformers 3.3.1, scikit-learn 1.5.2), with torch bumped to 2.8+cu128 because
# Blackwell GPUs (RTX Pro 6000 / B200) need >= cu128. Two copies differ only in relbench:
#   rb1 = relbench 1.1.0 (contemporary with the checkpoints)  -> should reproduce paper numbers
#   rb2 = relbench 2.1.2 (RelArena's pinned data version)      -> run B
set -euo pipefail
source "$(dirname "$0")/../jobs/env.sh"

RELGNN_COMMIT=cffdb8b54627e92c7dd112c1243dde739c90d35b
TP=$CODE/third_party
mkdir -p "$TP"
[ -d "$TP/RelGNN" ] || git clone -q https://github.com/snap-stanford/RelGNN "$TP/RelGNN"
git -C "$TP/RelGNN" fetch -q && git -C "$TP/RelGNN" checkout -q $RELGNN_COMMIT

command -v conda >/dev/null || { echo "conda not found: install Miniforge (or load your cluster's conda module)"; exit 1; }
mkdir -p "$CODE/envs/lock"
for tag in rb1 rb2; do
  prefix=$PROJ/envs/relgnn_official_$tag
  rb=$([ $tag = rb1 ] && echo 1.1.0 || echo 2.1.2)
  [ -x "$prefix/bin/python" ] || conda create -y -q -p "$prefix" python=3.10
  PY=$prefix/bin/python
  $PY -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  $PY -m pip install -q pyg-lib torch-scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
  $PY -m pip install -q torch-geometric pytorch-frame==0.2.3 sentence-transformers==3.3.1 \
      scikit-learn==1.5.2 "relbench==$rb" huggingface_hub
  $PY -c "import importlib.metadata as m, torch, torch_frame; print('$tag', torch.__version__, torch_frame.__version__, m.version('relbench'))"
  $PY -m pip freeze > "$CODE/envs/lock/relgnn_official_$tag.txt"
done
echo "OK official envs"
