#!/bin/bash
# Run manifest lines ("<env> <command...>") with that env's python.
#   bash jobs/run_line.sh jobs/manifests/repro.txt       # every line, in order
#   bash jobs/run_line.sh jobs/manifests/repro.txt 3     # line 3 only (0-based; used by SLURM arrays)
# A finished job skips itself (its output already exists), so rerunning is safe.
set -uo pipefail
MANIFEST=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")/.."
source jobs/env.sh

run() {
  local env_name=${1%% *} cmd=${1#* } py
  case "$env_name" in
    relarena)     py=$ENV_RELARENA/bin/python ;;
    official_rb1) py=$ENV_OFFICIAL_RB1/bin/python ;;
    official_rb2) py=$ENV_OFFICIAL_RB2/bin/python ;;
    *) echo "unknown env $env_name"; return 1 ;;
  esac
  (
    export XDG_CACHE_HOME=$(xdg_for_env "$env_name") PYTHONPATH=$CODE/src
    # torch >= 2.6 refuses to reload the graph cache that torch_frame 0.2.3 writes (official envs).
    if [[ $env_name == official_* ]]; then export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; fi
    echo "[$(date '+%F %T')] $env_name: $cmd"
    eval "${cmd/python/$py}"
  )
}

if [ $# -ge 2 ]; then
  line=$(sed -n "$(($2 + 1))p" "$MANIFEST")
  [ -n "$line" ] || { echo "no line $2 in $MANIFEST"; exit 1; }
  run "$line"
  exit $?
fi
failed=0
while IFS= read -r line <&3; do
  [ -n "$line" ] || continue
  run "$line" || { failed=$((failed + 1)); echo "FAILED: $line"; }
done 3< "$MANIFEST"
[ "$failed" -eq 0 ] || { echo "$failed job(s) failed"; exit 1; }
