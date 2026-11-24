"""Recompute RelArena's Elo board with RelGNN's self-reported numbers added as a method.

Uses RelArena's own `compute_leaderboard` on its checked-in seed-0 sweep
(`baseline_results/results.csv`) plus the `relgnn_MR` rows of
`baseline_results/reference_results.csv` (RelGNN paper numbers, transcribed by RelArena).
Elo comes from bootstrapped pairwise per-task comparisons, anchored at constant-global = 1000,
so the value shifts slightly between runs and depends on which methods are on the board.

Needs `bencheval` (RelArena's `leaderboard` extra), installed without dependencies into a side
directory so the locked experiment env is unchanged:
  uv pip install --python $ENV_RELARENA/bin/python --target $PROJ/envs/lb_extra --no-deps \
    "bencheval @ git+https://github.com/autogluon/tabarena.git@9f3878b882439cb885003b5f978676961b059b6d#subdirectory=packages/bencheval"
  cd third_party/relarena && PYTHONPATH=$PROJ/envs/lb_extra $ENV_RELARENA/bin/python ../../analysis/elo_with_reference.py
"""

from __future__ import annotations

import pandas as pd

from relarena.evaluation import compute_leaderboard, load_reference_results

res = pd.read_csv("baseline_results/results.csv")
ref = load_reference_results("baseline_results/reference_results.csv", methods=["relgnn_MR"])
lb = compute_leaderboard(res, reference=ref).reset_index()
lb = lb[["method", "elo", "elo+", "elo-"]].sort_values("elo", ascending=False)
print(lb.to_string(index=False, float_format=lambda x: f"{x:.0f}"))
e = lb.set_index("method")["elo"]
gap = e["relgnn_MR"] - e["relgnn-es"]
print(f"\nrelgnn_MR - relgnn-es = {gap:.0f} Elo; "
      f"expected head-to-head win rate of the self-reported numbers = {1 / (1 + 10 ** (-gap / 400)):.2f}")
