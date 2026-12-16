"""Explaining RelGNN predictions with FK links and with route instances (hyperedges).

Modules:
  load        released checkpoint + its graph inside RelArena's outer split (shared with B')
  subgraph    per-row computation subgraphs, sampled once and stored with the masks
  masks       link-level edge masks and hard edge deletion, wired into RelGNN's modules
  explainers  link explainers: Random, Occlusion, GNNExplainer (+ the others the link runs include)
  routes      route instances: enumeration, switch-off inside routes, soft gates, route explainers
  metrics     per-row fidelity (p_full, p_S, p_out)
  context     prediction with every link removed (p_empty)
  render      database rows for the case study
  run         link-level explanation runs; screen: forward-only subgraph statistics
"""
