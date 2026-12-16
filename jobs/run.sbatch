#!/bin/bash
# One array task = one line of a manifest ("<env> <command...>"). Finished runs skip
# themselves (their output CSV exists), so resubmitting a manifest is safe.
#
#   python3 jobs/manifest.py repro > jobs/manifests/repro.txt
#   sbatch --array=0-$(($(wc -l < jobs/manifests/repro.txt) - 1)) --export=ALL,MANIFEST=jobs/manifests/repro.txt jobs/run.sbatch
#
# site-specific: --account, --partition and --output below
#SBATCH --job-name=relgnn_gap
#SBATCH --account=p2026_0086_neu
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/work/neu/p2026_0086_neu/Elliot/relgnn_gap/_slurm/%x-%A_%a.out

set -euo pipefail
unset APPTAINER_BIND APPTAINER_BINDPATH
cd "${CODE:-$SLURM_SUBMIT_DIR}"   # submit from the repo root
source jobs/env.sh

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[ -n "$LINE" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $MANIFEST"; exit 1; }
ENV_NAME=${LINE%% *}
CMD=${LINE#* }
case "$ENV_NAME" in
  relarena)     PY=$ENV_RELARENA/bin/python ;;
  official_rb1) PY=$ENV_OFFICIAL_RB1/bin/python ;;
  official_rb2) PY=$ENV_OFFICIAL_RB2/bin/python ;;
  *) echo "unknown env $ENV_NAME"; exit 1 ;;
esac
# torch >= 2.6 refuses to reload the graph cache torch_frame 0.2.3 writes (official envs).
if [[ $ENV_NAME == official_* ]]; then export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; fi
export XDG_CACHE_HOME=$(xdg_for_env "$ENV_NAME")
export PYTHONPATH=$CODE/src
echo "[$(date -Is)] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[$(date -Is)] $ENV_NAME: $CMD"
eval "${CMD/python/$PY}"
echo "[$(date -Is)] done"
