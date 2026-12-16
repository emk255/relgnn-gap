# Explaining Relational Deep Learning

Code for the report. It does two things:
1. **Reproduces RelGNN** on four RelBench tasks (Table 1).
2. **Explains RelGNN with route instances (hyperedges)** instead of FK links, for Occlusion and GNNExplainer (Tables 2 and 5, Figure 2).

Each result has a script that prints it from the run outputs. Runs are grouped into phases. Each phase can run on one machine or as a SLURM array.

## Layout

```
src/relgnn_gap/
  configs.py            paper tasks; the authors' per-task model configs
  official_eval.py      Table 1 "Authors' eval": the authors' eval script on the released checkpoint
  eval_checkpoint.py    Table 1 "RelArena eval": the same checkpoint scored in RelArena's pipeline
  pin_stypes.py         column types read off each checkpoint (used whenever a checkpoint is loaded)
  run.py                Table 1 "Trained by us": RelArena training, --variant C1 (authors' config) or D (search)
  explain/
    load.py             released checkpoint + its graph in RelArena's split
    subgraph.py         per-row subgraphs: sampled once, stored, reused by every method
    masks.py            link masks and hard link deletion, wired into RelGNN's modules
    explainers.py       link explainers (Random, Occlusion, GNNExplainer, ...)
    routes.py           route instances: enumeration, switch-off, soft gates, route explainers
    run.py              link explanation runs (with metrics.py, context.py)
    screen.py           sampled-subgraph sizes (Table 3, "Links")
    render.py           database rows for the case study
analysis/
  table1.py             prints Table 1
  gnnexp_sets.py        FK links per row (input to row selection)
  oracle_subsets.py     row selection; p and p_empty per row
  route_explain.py      route-instance explanation runs
  route_compare.py      U per method and k -> route_compare.txt
  explain_tables.py     prints Tables 2 and 5 and hyperedge coverage
  case_study.py         prints Figure 2's row
  db_stats.py           Tables 3 and 4
jobs/   env.sh (paths), manifest.py (job lists per phase), run_phase.sh (run a phase locally or on SLURM),
        run_line.sh, run.sbatch, prefetch.sh (downloads)
envs/   build scripts and pip freezes for the three envs
```

## Implementation

- **Route instance:** τ = (atomic route src→mid→dst, mid row). Built by `routes.route_instances(..., gate="attn")`. A unit owns the mid row's attention edge mid→dst *inside that route only*. Dim-dim routes get one unit per edge. Units are shared by all layers.
- **Switching units off** (route Occlusion and all route scoring): `routes.route_keep` installs a forward pre-hook on each route module. The hook drops the attention edges of switched-off units before the conv runs, so the Eq. 5 softmax renormalizes over the kept terms. FUSE edges (SAGEConv src→mid) are never touched.
- **Soft gates** (route GNNExplainer): `routes.route_soft_masks` scales each attention-weighted message α·W_V h_fuse by σ(w_τ), after the softmax, via PyG's explain hook.
  - Loss: BCE toward the model's own p (preservation), plus 0.005·Σσ(w) and an entropy term averaged within each route.
  - Optimizer: Adam, lr 0.01, 100 steps, seed 0 (`gnnexplainer_route_pres_attn`).
- **Route Occlusion:** score(τ) = |p − p(τ switched off)|, one forward pass per unit (`occlusion_route_attn`).
- **Link baselines** (`explainers.py`):
  - Occlusion deletes one directed edge at a time from the input graph (`masks.keep_edges`). A link's score is the max over its two directions.
  - GNNExplainer (`gnnexplainer_pres`) learns one soft mask per directed edge, shared by every route and layer that reads it. It uses the same loss and settings as the route version.
- **Rows** (`oracle_subsets.py`): every test row with ≤ 12 FK links, plus 100 others drawn with `numpy.random.default_rng(0)`. p is the prediction on the full graph; p_empty is the prediction with all links deleted. The rows come from the stored subgraphs of the `_gent` link run, so every method sees identical subgraphs.
- **U** (`route_compare.py`): U = |p(G_S) − p| / |p − p_empty|, capped at 2, averaged over rows with |p − p_empty| ≥ 0.01.
  - Link explanations keep the top-k links on the input graph.
  - Table 2's route rows keep the top-k units inside their routes (`<method>[route]`).
  - Table 5 keeps those units' links on the input graph (`<method>[route_proj]`).

## Requirements

- Linux with an NVIDIA GPU. The wheels use CUDA 12.8 or newer.
- `conda` (e.g. Miniforge) and `python3`. The relarena build installs `uv` if it is missing.
- Internet access the first time, for packages, RelBench data and the released checkpoints from Hugging Face.
- A lot of RAM and disk for rel-stack. Building its graph cache used up to 256 GB of RAM on our machine.
- A SLURM cluster is optional. It only runs the many explanation jobs in parallel.

## Setup

Run everything from the repo root. Envs, data, caches and results all go under `work/`. To put them elsewhere, set `PROJ` (envs, results) or `SCR` (data and caches) before running anything, e.g. `export SCR=/scratch/$USER/relgnn`.

```bash
bash envs/build_relarena.sh        # env "relarena": clones relarena@f3a3ab3, torch 2.13, relbench 2.1.2
bash envs/build_official.sh        # envs "official_rb1/rb2": clones RelGNN@cffdb8b, relbench 1.1.0 / 2.1.2
for t in rel-f1:driver-dnf rel-f1:driver-top3 rel-stack:user-badge rel-stack:user-engagement; do
  bash jobs/prefetch.sh ${t%:*} ${t#*:} --warm   # data, checkpoint, graph cache
done
```

## Reproduce

`bash jobs/run_phase.sh <phase>` runs a phase's jobs one after another on this machine. To submit them as a SLURM array instead, add `--slurm` and your cluster's sbatch options, e.g. `bash jobs/run_phase.sh explain_links --slurm -A <account> -p <gpu-partition>`. Jobs whose output already exists skip themselves, so rerunning a phase is safe. `python3 jobs/manifest.py <phase>` prints a phase's commands.

**Table 1**
```bash
bash jobs/run_phase.sh repro          # 17 jobs
python3 analysis/table1.py            # add --latex for LaTeX rows
```

| Column | Run | Output in `work/results/` |
|---|---|---|
| RelGNN paper | – | `third_party/relarena/baseline_results/reference_results.csv` (`relgnn_MR`) |
| Authors' eval | `official_eval --label rb2` | `B_rb2[_noAcceptedAnswerId]/` |
| RelArena eval | `eval_checkpoint` | `Bprime[_noAcceptedAnswerId]/` |
| Authors' config | `run --variant C1 --seed 0` | `C1/` |
| Search tuned / default | `run --variant D --seed 0` | `D/` (the `selected` row / `config_tag=default`) |
| RelArena reported | – | `third_party/relarena/baseline_results/results.csv` (`relgnn-es`, seed 0) |
| Footnote (relbench 1.1.0) | `official_eval --label rb1` | `B_rb1/` |

On rel-stack, the checkpoint loaders drop the weights for `posts.AcceptedAnswerId`, a foreign key that relbench 2.x removed (`--drop-relation AcceptedAnswerId`).

**Tables 2 and 5, coverage** (driver-dnf, driver-top3, user-engagement). Run these after `repro`: `eval_checkpoint` builds the pinned graph that every explanation job loads. Outputs go to `work/results/EXPLAIN/`.
```bash
bash jobs/run_phase.sh explain_links      # 60 jobs: link runs <run>, <run>_pres, <run>_gent
bash jobs/run_phase.sh explain_sets       # 3 jobs (CPU): FK links per row
bash jobs/run_phase.sh explain_rows       # 24 jobs: <run>_gent_oracle
bash jobs/run_phase.sh explain_routes     # 24 jobs: <run>_gent_route
bash jobs/run_phase.sh explain_compare    # 3 jobs (CPU): <run>_gent_route/route_compare.txt
python3 analysis/explain_tables.py        # add --latex for LaTeX rows
```
Keep the link runs' explainer lists and `--gnnexp-seeds 1,2` exactly as `manifest.py` writes them. The lists include methods the paper does not report. Subgraphs are sampled lazily and share torch's global RNG with the explainers, and GNNExplainer reseeds that RNG. So these lists decide which subgraph each row gets. GNNExplainer values can also shift slightly across GPUs.

**Figure 2** (driver-top3, row 229)
```bash
source jobs/env.sh && $ENV_RELARENA/bin/python analysis/case_study.py
```

**Tables 3 and 4**
```bash
bash jobs/run_phase.sh stats   # Links: median_edges in work/results/EXPLAIN_SCREEN/<task>/summary.json; the rest: work/results/db_stats.json
```

## Appendix D: hard-mask GNNExplainer

*TODO: code location, commands and the script that prints its table.*
