#!/bin/bash
# Download a RelBench dataset and warm RelArena's RelGNN graph cache (inner + outer
# graphs; shared by every task on the dataset). CPU-bound, so no GPU.
#
#   sbatch --export=ALL,DATASET=rel-f1,TASK=driver-dnf jobs/warm_cache.sbatch
#
# site-specific: --account, --partition and --output below
#SBATCH --job-name=relgnn_warm
#SBATCH --account=p2026_0086_neu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/work/neu/p2026_0086_neu/Elliot/relgnn_gap/_slurm/%x-%j.out

set -euo pipefail
unset APPTAINER_BIND APPTAINER_BINDPATH
cd "${CODE:-$SLURM_SUBMIT_DIR}"   # submit from the repo root
source jobs/env.sh
echo "[$(date -Is)] warming $DATASET ($TASK) on $(hostname)"
"$ENV_RELARENA/bin/python" -m relarena.models.relgnn.warm_cache \
  --dataset "$DATASET" --task "$TASK" --cache-dir "$RELARENA_CACHE_DIR"
echo "[$(date -Is)] done"
