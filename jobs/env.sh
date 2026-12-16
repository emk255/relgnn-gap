# Shared paths for every job and build script. Source, don't execute.
# ---- site-specific: edit these three for your cluster ----
export ACCOUNT=p2026_0086_neu                               # SLURM account
export PROJ=/work/neu/p2026_0086_neu/Elliot/relgnn_gap      # envs, results, logs
export SCR=/scratch/kim_elliot_neu/relgnn_gap               # data + caches (big)
# ----------------------------------------------------------
export CODE=${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # this repo

export ENV_RELARENA=$PROJ/envs/relarena                     # uv venv, python 3.11, RelArena lockfile
export ENV_OFFICIAL_RB1=$PROJ/envs/relgnn_official_rb1      # conda py3.10, relbench 1.1.0 (era of the RelGNN release)
export ENV_OFFICIAL_RB2=$PROJ/envs/relgnn_official_rb2      # same, relbench 2.1.2 (RelArena's data version)

export RELARENA_CACHE_DIR=$SCR/relarena_cache               # RelArena graph caches
# pooch -> relbench DBs/tasks land in $XDG_CACHE_HOME/relbench. Kept separate per relbench
# version: 1.1.0's pinned task hashes no longer match the server, so rb1 computes its task
# tables from the DB locally and must never share (or clobber) the 2.1.2 cache.
xdg_for_env() { case "$1" in official_rb1) echo "$SCR/xdg_cache/rb1" ;; *) echo "$SCR/xdg_cache/rb2" ;; esac; }
export XDG_CACHE_HOME=$(xdg_for_env relarena)
export HF_HOME=$SCR/hf                                      # GloVe sentence-transformer + RelGNN checkpoints
export UV_CACHE_DIR=$SCR/uv_cache
export PIP_CACHE_DIR=$SCR/pip_cache
export RESULTS=$PROJ/results
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$PROJ/envs" "$PROJ/_slurm" "$RESULTS" "$RELARENA_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME"
