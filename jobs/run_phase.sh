#!/bin/bash
# Write a phase's manifest (jobs/manifest.py) and run it.
#   bash jobs/run_phase.sh repro                           # on this machine, one job after another
#   bash jobs/run_phase.sh repro --slurm [sbatch options]  # as a SLURM array, e.g. --slurm -A acct -p gpu
set -euo pipefail
cd "$(dirname "$0")/.."
PHASE=$1; shift
mkdir -p jobs/manifests
M=jobs/manifests/$PHASE.txt
python3 jobs/manifest.py "$PHASE" > "$M"
N=$(grep -c . "$M")
if [ "${1:-}" = --slurm ]; then
  shift
  sbatch --array=0-$((N - 1)) --export=ALL,MANIFEST="$M" "$@" jobs/run.sbatch
else
  echo "$PHASE: $N job(s), running locally"
  bash jobs/run_line.sh "$M"
fi
