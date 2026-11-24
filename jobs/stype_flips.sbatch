#!/bin/bash
#SBATCH --job-name=stype-flips
#SBATCH --account=p2026_0086_neu
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=6:00:00
#SBATCH --output=/work/neu/p2026_0086_neu/Elliot/relgnn_gap/_slurm/%x-%j.out
# Column-type flip rates for one dataset/task (src/relgnn_gap/stype_flips.py).
#   sbatch jobs/stype_flips.sbatch rel-stack user-badge 200
set -euo pipefail
source "$HOME/relgnn-gap/jobs/env.sh"
export PYTHONPATH=$CODE/src
cd "$CODE"
"$ENV_RELARENA/bin/python" -m relgnn_gap.stype_flips --dataset "$1" --task "$2" --n-draws "${3:-200}"
