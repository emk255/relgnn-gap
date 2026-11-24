# Findings log

## 2026-11-16: Step 0 (RelArena checked-in seed-0 results, no compute)
Source: `python3 analysis/baseline_results.py` on relarena@f3a3ab3 `baseline_results/`.

| task | paper (A) | relgnn-es tuned | relgnn-es default | best inner-val | graphsage test | per-entity const |
|---|---|---|---|---|---|---|
| rel-f1/driver-dnf | 0.7529 | 0.7261 | 0.7035 | 0.6642 | 0.7172 | 0.6992 |
| rel-f1/driver-top3 | 0.8569 | 0.7589 | 0.7350 | 0.7079 | 0.7259 | 0.5565 |
| rel-stack/user-badge | 0.8898 | 0.6206 | 0.6041 | **0.8938** | 0.8887 | 0.7889 |
| rel-amazon/item-churn | 0.8264 | 0.7856 | 0.7746 | 0.8124 | 0.8305 | 0.7288 |
| rel-trial/study-outcome | 0.7124 | 0.6574 | 0.6734 | 0.6636 | 0.6862 | 0.5 |

**user-badge is not a tuning problem.** All 11 relgnn-es configs reach 0.886–0.894 inner-val AUROC, matching the paper's 0.8898 and GraphSAGE's 0.900 val. The full-refit `relgnn` variant does the same. Yet every config scores only 0.60–0.62 on test, both default and tuned, while GraphSAGE goes 0.900 val → 0.889 test in the same harness. So the model trains fine on the inner split (DB censored at val_timestamp) and breaks only in the outer phase (DB censored at test_timestamp, which has its own graph cache). The suspects are RelGNN-specific outer-phase pieces: the outer graph artifact, atomic routes or `subgraph_type` sampling on the larger outer graph, or the ES checkpoint pick on outer val. More tuning cannot fix this. B′ (checkpoint on RelArena's outer graph) and a DIAG run, which logs per-epoch outer val and the prediction distribution, should localize it.

The other four tasks have ordinary gaps of 0.03–0.10. The configs RelArena sampled differ a lot from the authors' (e.g. driver-dnf authors: heads=1, batch 256; top3: simplified_MP; item-churn: 4 layers, 256 ch, 16 heads, batch 2048).

The 10 sampled configs are **identical across tasks** (seed 0 drives the same ConfigSpace draw everywhere). For example, r1 is always 128ch/2L/4h/sum/64nbr/bidir/lr=1.1e-3. So "10 trials" is really one fixed set of 10 configs for the whole benchmark. More seeds widen coverage, and the E50 pool (seeds 0–4) is 50 distinct configs.

## Code-level differences, RelArena relgnn vs official (inspection)
- Same: vendored `RelGNN_Model` (verbatim upstream), GloVe text embedder, `get_stype_proposal`, 2-hop sampling with `num_neighbors/2**i`, `temporal_strategy=uniform`, `batch_norm`.
- Different: batch size is fixed at 512 (authors use 128–4096); there is no lr/epochs info from the authors; the search space excludes heads ∈ {1, 32, 64} and `simplified_MP`; splits are nested temporal; relbench is 2.1.2 vs the ≤1.1.0 contemporary with the checkpoints (HF upload 2025-06-12).

## 2026-11-16: F1 milestone (job 1820934, rtx-devel, RTX PRO 6000, rel-f1/driver-dnf, seed 0)

| run | result |
|---|---|
| B_rb1 (official script, relbench 1.1.0) | **failed**: checkpoint does not load (encoder shape mismatch) |
| B_rb2 (official script, relbench 2.1.2) | **failed**: same mismatch |
| B′ (checkpoint in RelArena pipeline) | **failed to load**: 9 missing keys, 4 shape mismatches |
| C1 (authors' config, RelArena training, batch 512) | inner-val 0.6393, test **0.6553** |
| D (RelArena 10-trial search) | selects r2 (val 0.6895), test **0.7033**; default test 0.6482. 254 s wall |
| RelArena checked-in D, same seed/configs | selects r2 (val 0.6642), test 0.7261; default test 0.7035 |

### Column types are inferred from a random sample (nondeterministic)
`relbench.modeling.utils.get_stype_proposal` (1.1.0 and 2.1.2 alike) runs
`infer_df_stype(df.sample(min(1_000, len(df))))` with **no seed**. Columns whose
cardinality is near torch_frame's categorical threshold flip between numerical and
categorical from one graph build to the next. Evidence on rel-f1:
- The checkpoint's numerical-encoder means match today's data exactly: qualifying
  [number, position] = [12.338, 11.389]; constructor_standings [points, position, wins].
  So the data is unchanged, and the authors had all of these columns as numerical.
- The official script's fresh `stypes.json` drew `qualifying.position = categorical`.
  RelArena's graph drew a different column as categorical in constructor_standings.
  A direct call a minute later drew all-numerical.

Consequences:
1. The released checkpoints only load if the column types are pinned to the authors'
   draw. This can be reconstructed from the checkpoint's encoder buffers.
2. In RelArena, each graph cache (per dataset × phase: inner and outer) freezes one random
   draw. **Tuning (inner graph) and the final fit (outer graph) can see different feature
   encodings**, and GraphSAGE and RelGNN each have their own draws. This is a candidate
   mechanism for user-badge: good inner-val on every config, then collapse on the outer graph.
   Check it by measuring how often each rel-stack column flips over repeated draws.

### Run-to-run noise is large on F1
Same 11 configs, seed, GPU model and lockfile as RelArena, yet per-config inner-val differs
by up to ±0.04 and the selected test score by 0.023 (0.7033 vs 0.7261). Part of this is the
type-inference draw above (our graph cache ≠ theirs), and part is GPU nondeterminism.
On F1 (val = 566 rows), config selection is close to noise, so ≥3 seeds and ideally fixed
column types are needed before attributing any F1 gap.

## 2026-11-16: checkpoint runs with pinned column types (job 1821950, rel-f1/driver-dnf)
Pinning (`src/relgnn_gap/pin_stypes.py`): every rel-f1 table matches the checkpoint
uniquely, and the pins are identical under relbench 1.1.0 and 2.1.2. The authors' draw had
qualifying.position and constructor_standings.position both numerical. Over 400 seeded
random builds, 26% encode at least one of them as categorical instead.

| step | run | test AUROC | change |
|---|---|---|---|
| A | paper | 0.7529 | |
| B_rb1 | checkpoint, official script, relbench 1.1.0 | 0.7576 | +0.005 (reproduces A) |
| B_rb2 | checkpoint, official script, relbench 2.1.2 | 0.7574 | −0.000 (**no data-version effect**) |
| B′ | checkpoint, RelArena outer-split graph + loader + infer | 0.7487 (outer val 0.7961) | −0.009 |
| C1 | RelArena training, authors' config, batch 512, seed 0 | 0.6553 (inner val 0.6393) | **−0.093** |
| D | RelArena 10-trial search, seed 0 (ours / RelArena's) | 0.7033 / 0.7261 | |

B′ load: 0 missing, 0 unexpected, 0 shape mismatches; only the 7 `timestamp.fill_values`
buffers new in pytorch-frame 0.3.0 differ. The numerical means agree exactly (max diff 0).

Reading: on driver-dnf, **the authors' trained weights do well inside RelArena's pipeline**
(0.749 vs 0.757). RelArena's data, splits, graph construction and inference cost at most
~0.01, and part of that may be neighbor-sampling noise (to be checked with sampling seeds).
The loss shows up when RelArena *trains* the model: the same architecture and config
drop to 0.655. So the gap here is in the training recipe (batch size, lr, epochs/steps,
early stopping, or column-type draw), not the implementation of the model or pipeline.
Caveats: C1 is one seed on a noisy task, and we can't verify how the checkpoint was
trained or selected, so its outer-val 0.796 may be optimistic. The test score is the fair comparison.

## 2026-11-16: F1 training-recipe grid (job 1822559, rel-f1/driver-dnf)
Authors' model config (layers 2, ch 128, heads 1, sum, nbr 128, directional), RelArena's
`relgnn-es` training loop (best-inner-val epoch, no refit), 2×2×2×2 grid: column types
(R = RelArena's cached random draw, P = pinned to the checkpoint's), batch 512/256,
lr 0.005/0.001, epochs 10/40. 3 seeds per cell, 48 runs, all completed. Summary script:
`analysis/f1_grid.py`; cells in `$RESULTS/f1_grid_cells.csv`.

Main effects on test AUROC (mean over the other factors, n=24 per level):

| factor | levels | effect |
|---|---|---|
| lr | 0.001: 0.713 ± 0.015 / 0.005: 0.677 ± 0.044 | **−0.037 at RelArena's default 0.005** |
| column types | pinned 0.703 / random 0.686 | +0.017 for pinned, almost all of it in lr-0.005 cells |
| batch | 512: 0.703 / 256: 0.687 | +0.017 for 512 (again driven by lr-0.005 cells) |
| epochs | 10: 0.699 / 40: 0.691 | −0.009 (train loss keeps falling, test does not) |

- Best cell: pinned, bs 256, lr 0.001, 10 ep: **0.721 ± 0.014**. Every lr-0.001 cell sits
  in 0.704–0.721. RelArena's stock recipe (R, 512, 0.005, 10) gives 0.695 ± 0.013.
- At lr 0.001, pinned vs random differs by −0.015…+0.011 (noise). At lr 0.005 the differences
  are bigger (up to +0.076) but come with seed sd up to 0.06 and collapsed predictions
  (final pred std ≈ 0.05 on some runs). **Column types matter little once training is stable.**
  The earlier smoke result (pinned 0.716 vs C1 0.655) was mostly a low C1 draw: the same
  config and seed in the grid's random-type cell gives 0.681 (same-seed rerun noise ≈ 0.025,
  GPU nondeterminism).
- **Inner val does not predict test.** Pearson r = −0.17 over the 48 runs and −0.09 over the 16
  cell means. Picking the highest-inner-val run per seed would have selected test scores of
  0.611, 0.704 and 0.709. On driver-dnf, selection by inner val is close to random, so a bigger
  tuning budget (E) should not be expected to help here.
- B′ under 5 neighbor-sampling seeds: 0.7487 ± 0.0002. The −0.009 B→B′ step is systematic, not
  sampling noise. The cause is still unidentified (candidates: RelArena's outer split/test
  table vs relbench's, and loader differences).
- Best single run of 48: 0.740. The checkpoint's 0.749 (0.757 in the official script) is above
  every from-scratch run.

Decomposition on driver-dnf, as far as F1 supports it:

| step | test | change |
|---|---|---|
| paper / checkpoint (official script) | 0.753 / 0.757 | |
| checkpoint in RelArena pipeline (B′) | 0.749 | −0.009 pipeline (systematic) |
| best from-scratch recipe here (lr 0.001, 3-seed mean) | 0.721 | −0.028 training from scratch vs released weights |
| RelArena stock recipe, authors' config | 0.695 | −0.026, mostly lr 0.005 |
| RelArena leaderboard (tuned / default) | 0.726 / 0.704 | the tuned number is within the from-scratch range |

Reading: on F1, RelArena's tuned number is roughly what honest from-scratch training gets. The
paper/checkpoint is ~0.03 above any recipe we tried, which points to an unreleased training
recipe or checkpoint selection (e.g. best of many seeds) rather than a RelArena defect. With
per-run sd ≈ 0.015–0.02 and inner val uncorrelated with test, F1 alone cannot tell those apart.
Column types are not the F1 story. Whether they are the user-badge story is a separate, still
open question.

## 2026-11-16: rel-stack column-type flips (job 1823482, user-badge splits)
`src/relgnn_gap/stype_flips.py`, 200 seeded `get_stype_proposal` draws on each of RelArena's
inner and outer censored DBs (`$RESULTS/stypes/rel-stack__user-badge/flips.json`).

Code check first: RelArena's shared GNN graph code (`_shared/gnn/_vendor/graph.py::propose_stypes`,
used by GraphSAGE) samples with a fixed seed. **RelGNN's own preprocessing
(`relgnn/preprocessing.py::_materialize`) still calls relbench's unseeded `get_stype_proposal`.**
The RelGNN graph cache key is (dataset, fingerprint, phase), shared by `relgnn` and `relgnn-es` and
by every config. So each phase freezes one random draw for all RelGNN runs on that dataset.

| column | inner | outer |
|---|---|---|
| posts.PostTypeId | categorical 16% (32/200) | categorical 18% (36/200) |
| votes.VoteTypeId | never flips | categorical 0.5% (1/200) |
| every other feature column (all 7 tables) | stable | stable |

- P(inner and outer RelGNN graphs encode some column differently) = **0.29**.
- The authors' checkpoint (pinned uniquely) has PostTypeId numerical, the modal draw. GraphSAGE's seeded
  proposal is also numerical on both phases.

Reading: the type-mismatch mechanism exists on rel-stack, but it can only touch one column (PostTypeId,
a post-type code in the posts table) and only in ~30% of builds. Given that column types moved F1
by ≲0.02 under stable training, a 0.89 → 0.61 collapse on every config from this single column is
**unlikely**. It is not ruled out, because we can't see which draw RelArena's own cache got. The decisive cheap test is B/B′ on
user-badge: score the released checkpoint inside RelArena's outer pipeline (pinned types,
inference only). B′ ≈ 0.89 → pipeline fine, the collapse happens in training; B′ ≈ 0.6 → the outer
split/graph/test path is broken for this task.

## 2026-11-16: user-badge checkpoint does not fit today's rel-stack schema (job 1823529)
Both B_rb2 (official script) and B′ fail to load the released user-badge checkpoint. The column types
pin uniquely, so the cause is something else: **the checkpoint has 80 extra tensors, one set per layer
(4) and direction, for a posts→posts edge through `posts.AcceptedAnswerId`.**

- relbench 1.1.0 `datasets/stack.py` declares `AcceptedAnswerId: "posts"` as a foreign key.
- relbench 2.x adds `AcceptedAnswerId` to the "remove time leakage columns" drop list and removes the
  fkey. Today's served `rel-stack/db.zip` is the 2.x one: posts columns are Id, OwnerUserId, PostTypeId,
  ParentId, OwnerDisplayName, Title, Tags, ContentLicense, Body, CreationDate. That explains why
  1.1.0's pinned DB hash fails for rel-stack but not for rel-f1.
- The authors therefore trained every rel-stack checkpoint on a graph with an edge RelBench now calls
  a time leak. An answer is usually accepted after the question was posted, so that edge can carry
  future information. RelArena (relbench 2.1.2) never sees it.
- The 1.1.0 DB can't be rebuilt. The raw dump `relbench-forum-raw.zip` returns 404 at
  relbench.stanford.edu and star-project.stanford.edu, so **B_rb1 for rel-stack is not possible**
  from official sources.

This is a data-version difference between the paper and RelArena on all rel-stack tasks. It does
not by itself explain RelArena's user-badge collapse: RelArena trains and tests on the same 2.x data,
its inner val is 0.89, and GraphSAGE reaches 0.889 test there.

Next (job 1823693): score the checkpoint with the AcceptedAnswerId weights dropped
(`--drop-relation AcceptedAnswerId`), once with the official script (B_rb2_noAcceptedAnswerId) and once
in RelArena's pipeline (Bprime_noAcceptedAnswerId). That is a lower bound for the checkpoint, but
the two are directly comparable. If they agree, RelArena's outer pipeline is not the user-badge problem.

**Result (job 1823693): Bprime_noAcceptedAnswerId = test 0.8887, outer val 0.8976.** All other
tensors load (0 missing, 0 shape mismatch, means identical). So inside RelArena's outer pipeline
(its split, graph construction, loader, inference) the released weights reach the paper's 0.8898,
even without the leaky edge. **RelArena's user-badge collapse (0.60–0.62 for every config) is in
training, not in its data or pipeline**, and the AcceptedAnswerId edge is worth ≲0.001 here.
(B_rb2_noAcceptedAnswerId failed for an unrelated reason: torch ≥ 2.6 refuses to reload the graph
cache torch_frame 0.2.3 wrote. Rerun with TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 as job 1823895.)

Inner and outer phases in RelArena use the same train rows and the same code. Only the DB cutoff
(hence the graph) and the val/test tables differ. Next diagnostic: train RelArena's default config
with per-epoch logging of outer-val AUROC and a labelled test probe (`relgnn_patched.py`,
RELGNN_GAP_DIAG_TEST=1), to see whether outer val is also bad or only test is.
**Cross-check (job 1823906): B_rb2_noAcceptedAnswerId (official script) = 0.8887**, identical to
B′ (0.8887). For user-badge, RelArena's pipeline and the official one give the same score from the
same weights.

| step | test AUROC |
|---|---|
| A: paper | 0.8898 |
| B (official script, today's data, AcceptedAnswerId weights dropped) | 0.8887 |
| B′ (RelArena pipeline, same) | 0.8887 (outer val 0.8976) |
| RelArena relgnn-es, default / tuned (their seed-0 results) | 0.6041 / 0.6206 |

## 2026-11-16: user-badge collapse does NOT reproduce (DIAG job 1823960)
RelArena relgnn-es **default config, seed 0**, relarena@f3a3ab3, same uv.lock, RTX PRO 6000, our own
RelGNN graph cache (warm job 1823959), run through `relgnn-es-patched` (identical training,
plus logging and a labelled test probe in the outer phase):

| | ours | RelArena checked-in |
|---|---|---|
| inner val (selection) | 0.8884 | 0.8874 |
| **test** | **0.8738** | **0.6041** |

Per epoch (analysis/diag_summary.py): outer val 0.875–0.886 and test probe 0.864–0.874 at **every**
epoch. Loss and prediction spread are the same in both phases, so nothing collapses at any point.
The RelArena user-badge numbers (relgnn-es 0.6041 default / 0.6206 tuned, every config 0.60–0.62,
`relgnn` refit too) are unchanged since the repo's first commit (544ad28, 2026-08-15), so they were
produced with pre-extraction code that isn't public. GraphSAGE's row (0.8876) dates from the same commit.

Ruled out:
- the in-place dangling-FK scrub that corrupted outer splits (fixed in `_copy_timeless_tables`).
  It only touches timeless tables, and every rel-stack table has a time column.

Still open, tested in job 1828260:
- stock `relgnn-es` (no patch), default config, to confirm 0.87 without our wrapper;
- outer graph with `posts.PostTypeId` categorical (the 17% draw);
- which draw our own cache got (`relgnn_gap.inspect_graph`).
If none of these reproduce 0.60, the published number most likely comes from an earlier RelArena
code/graph version (e.g. the graph-cache v1 that `_validate_graph` refers to), and a rerun at
the current commit would fix RelArena's user-badge entry.

**Follow-ups (job 1828260):**

| run | val | test |
|---|---|---|
| DIAG (patched + logging), default config | 0.8884 | 0.8738 |
| **stock `relgnn-es`, no patch**, default config | 0.8878 | **0.8759** |
| default config, outer graph with posts.PostTypeId **categorical** | 0.8839 | 0.8768 |
| RelArena checked-in, default config | 0.8874 | 0.6041 |

Our cache drew PostTypeId numerical in both phases (`relgnn_gap.inspect_graph`). Neither our
wrapper nor the column-type draw explains 0.60. **Conclusion: RelArena's RelGNN user-badge entry
does not reproduce at the current commit.** Three runs give 0.874–0.877. The published 0.60–0.62
most likely come from pre-2026-08-15 code or graph artifacts. Worth reporting to RelArena.

**Elo impact is small.** Replacing relgnn-es's selected user-badge test score with 0.8759 and
recomputing the models board (RelArena's compute_leaderboard) moves relgnn-es from 1527 to
**1544 (+17)**, and nothing else moves by more than ±5. user-badge is 1 of 21 tasks, so the bulk of the
335–446 Elo gap must come from smaller per-task losses across many tasks (like driver-dnf's
~0.03–0.05), not from this one entry.

## Explanations: RelGNN on rel-f1/driver-dnf (full run, jobs 1896728 / 1896729)

702 test rows, 502 with links. At τ=0.579 the model predicts DNF for nearly everyone:
495 TP, 205 FP, 2 TN, 0 FN. Context: 411 opposes, 73 neutral, 18 supports.
Mean P(DNF) is 0.846 with links and 0.944 with no links.

Model-focus characterization (prob), FK-link unit, hard top-k:

| explainer | k=1 | k=10 | k=50 | k=100 |
|---|---|---|---|---|
| occlusion | **0.184** | **0.177** | **0.150** | **0.158** |
| gnnexplainer | 0.019 | 0.087 | 0.139 | 0.151 |
| random | 0.019 | 0.091 | 0.125 | 0.113 |
| ig | 0.032 | 0.068 | 0.116 | 0.144 |
| saliency | 0.019 | 0.039 | 0.074 | 0.096 |
| distance | 0.001 | 0.020 | 0.039 | 0.062 |

- GNNExplainer is not distinguishable from Random at k≤20. On "opposes" entities at k=10 it scores 0.102, against Random's 0.107.
- Accuracy-fidelity under model focus equals phenomenon focus in every row. This is a property of binary labels, not a bug: when y≠ŷ, |1[ŷ=y]−1[ŷ'=y]| = |1[ŷ=ŷ]−1[ŷ'=ŷ]|.
- Occlusion puts 56% of its mass on standings←races links. Every gradient method and GNNExplainer spreads mass about evenly (≈ Distance/Random).
- GNNExplainer top-10 Jaccard across 3 init seeds is 0.33.

GNNExplainer sweep (100 drivers, 37 with links), GNNExplainer edge-mask levels:

| setting | mean mask | share of knobs < 0.05 | charact k=10 / k=50 |
|---|---|---|---|
| default (lr 0.01, 100 ep) | 0.27 | 0% | 0.088 / 0.153 |
| 500 epochs | 0.07 | **94%** | 0.078 / 0.197 |
| lr 0.1 | 0.06 | **94%** | 0.080 / 0.197 |
| phenomenon focus | 0.30 | 0% | 0.070 / 0.172 |

Given more optimization, GNNExplainer drives 94% of the knobs to ~0 and keeps a few near 1 (max−min ≈ 1.0). That is what the "empty mask is optimal when links oppose" argument predicts. The default setting stops at ~0.27 only because it runs out of steps. occlusion_signed ≈ occlusion under hard top-k (k=10: 0.214 vs 0.205).
