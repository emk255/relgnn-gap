"""Explaining RelGNN predictions on RelBench tasks (GNNExplainer + GraphFramEx-style metrics).

Modules:
  load       released checkpoint + its graph inside RelArena's outer split (shared with B')
  subgraph   per-entity computation subgraphs, sampled once and cached
  masks      per-edge-type edge masks and per-(table, column) masks wired into RelGNN
  explainers Random, Distance, Saliency, IG, Occlusion, GNNExplainer
  metrics    fidelity+/- and characterization (Amara et al., GraphFramEx, arXiv 2206.09677)
  run        CLI driver
"""
