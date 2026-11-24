#!/bin/bash
# Push local code to aicr:~/relgnn-gap (third_party is cloned on the cluster itself).
# Pull results back with:  ./sync.sh pull
set -euo pipefail
cd "$(dirname "$0")"
if [ "${1:-push}" = pull ]; then
  mkdir -p results_local
  rsync -az aicr:/work/neu/p2026_0086_neu/Elliot/relgnn_gap/results/ results_local/
  rsync -az aicr:relgnn-gap/envs/lock/ envs/lock/
else
  rsync -az --delete --exclude third_party --exclude .git --exclude results_local --exclude envs/lock ./ aicr:relgnn-gap/
fi
