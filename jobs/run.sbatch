#!/bin/bash
# SLURM array wrapper: array task i runs line i of $MANIFEST. Submit it with
# `bash jobs/run_phase.sh <phase> --slurm [sbatch options]`; pass your cluster's account,
# partition, etc. as sbatch options there. Logs: slurm-<job>_<task>.out in the repo root.
#SBATCH --job-name=relgnn_gap
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec bash jobs/run_line.sh "$MANIFEST" "$SLURM_ARRAY_TASK_ID"
