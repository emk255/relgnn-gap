# relgnn-gap

This project decomposes the RelGNN gap in RelArena-α (arXiv 2608.16319). RelArena's RelGNN scores about 450 Elo below the self-reported numbers. The method changes one thing at a time on 5 tasks and runs on the aicr cluster.

| Run | What | Isolates |
|---|---|---|
| A | paper number (`relgnn_MR` in RelArena's reference_results) | – |
| B_rb1 | released HF checkpoint + official `relgnn_task_node.py`, relbench 1.1.0 | should reproduce A |
| B_rb2 | same, relbench 2.1.2 (RelArena's data version) | data version |
| B′ | same checkpoint in RelArena's graph + loader + infer path | pipeline/inference |
| C1 | `relgnn-es` trained with the authors' config, batch fixed at 512 | training recipe/protocol |
| C2 | `relgnn-es-patched`, authors' config incl. batch size | batch-size restriction |
| D | `relgnn-es` 10-trial RelArena search, seeds 0–2 | tuning budget |
| E50 | best inner-val of 5 pooled 10-trial shards → refit seeds 0–2 | bigger budget |

The official repo has **no training script**. `relgnn_task_node.py` only evaluates the released checkpoints, so the authors' lr, epochs and steps are unknown. C-runs therefore use RelArena's lr=0.005 and its 10 epochs × 2000 steps.

## Layout
- `src/relgnn_gap/` contains:
  - `configs.py`: tasks, A numbers, the authors' configs
  - `run.py`: C1/C2/D/FIXED/DIAG runs through `relarena.runner.run_experiment`
  - `eval_checkpoint.py`: B′
  - `official_eval.py`: B
  - `relgnn_patched.py`: relgnn-es plus configurable batch size and per-epoch diagnostics
- `jobs/` holds `env.sh` (all paths), `run.sbatch` (manifest-driven array), `warm_cache.sbatch` and `manifest.py`.
- `envs/` holds the build scripts and the `lock/` pip freezes.
- `analysis/` holds `baseline_results.py` (Step 0, no compute) and `collect.py` (the A–E table).

## Workflow
```bash
./sync.sh                       # push code to aicr:~/relgnn-gap
ssh aicr 'cd relgnn-gap && python3 jobs/manifest.py f1 > jobs/manifests/f1.txt'
ssh aicr 'cd relgnn-gap && sbatch --array=0-4 --export=ALL,MANIFEST=jobs/manifests/f1.txt -p rtx-devel -t 4:00:00 jobs/run.sbatch'
./sync.sh pull && python3 analysis/collect.py results_local
```

On the cluster, envs and results live in `/work/neu/p2026_0086_neu/Elliot/relgnn_gap/`. Data and graph caches live in `/scratch/kim_elliot_neu/relgnn_gap/`. RelArena is pinned at `f3a3ab3`, RelGNN at `cffdb8b`, and relbench at 2.1.2.

See `NOTES.md` for findings.

## Explanations (class project: GraphFramEx for Relational Deep Learning)
`src/relgnn_gap/explain/` explains single RelGNN predictions with GraphFramEx's explainers and metrics:
- `masks.py`: per-link-type edge masks and per-column masks, routed into RelGNN's modules
- `explainers.py`: the explainers themselves
- `metrics.py`: fidelity and characterization
- `run.py`: runs a full explanation study on one task
- `screen.py`: forward-only screen for picking tasks
- `render.py`: case studies printed as database rows
- `analysis/explain_summary.py`: summary tables
Results and findings are in `NOTES.md`.

## Third-party code (not in this repo)
Clone both into `third_party/`:
```
git clone https://github.com/snap-stanford/RelGNN third_party/RelGNN && git -C third_party/RelGNN checkout cffdb8b
git clone https://github.com/PriorLabs/relarena third_party/relarena && git -C third_party/relarena checkout f3a3ab3
```
