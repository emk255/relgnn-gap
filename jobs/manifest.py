"""Print a job manifest: one job per line, "<env> <command...>" (run with jobs/run_phase.sh).

Phases (run in this order; each later phase reads the outputs of the earlier ones):
  repro            Table 1: released checkpoint (B_rb1, B_rb2, B') and RelArena training (C1, D)
  explain_links    link-level explanation runs (base / _pres / _gent per task)
  explain_sets     FK links per row on the stored subgraphs (gnnexp_sets.py; CPU)
  explain_rows     row selection + p, p_empty on the stored subgraphs (oracle_subsets.py)
  explain_routes   route-instance explanation runs on those rows (route_explain.py)
  explain_compare  U per method and k -> <run>_gent_route/route_compare.txt (route_compare.py; CPU)
  stats            Tables 3/4: sampled-subgraph sizes (explain.screen) and database stats (db_stats.py)

  python3 jobs/manifest.py repro > jobs/manifests/repro.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.configs import EXPLAIN_TASKS, TASKS  # noqa: E402

M = "python -m relgnn_gap"
EX = "$RESULTS/EXPLAIN"

# rel-stack: the released checkpoints were trained without this relation (Table 1 footnote).
DROP = {"rel-stack": " --drop-relation AcceptedAnswerId"}

# Link runs exactly as originally run. Each row's subgraph is sampled after the explainers
# listed before it, so these lists (incl. explainers the paper does not report) are kept.
BASE_TOP3_ENG = "random,distance,saliency,ig,occlusion,occlusion_signed,gnnexplainer,gnnexplainer_basic"
PRES = "random,gnnexplainer_basic,gnnexplainer_pres,gnnexplainer_pres_tied,gnnexplainer_pres_global"
GENT = "random,gnnexplainer,gnnexplainer_global"

# Per task: extra flags, tag prefix, base explainer list (None = run.py default), link shards,
# row/route shards.
EXPLAIN = {
    ("rel-f1", "driver-dnf"): ("", "", None, 8, 10),
    ("rel-f1", "driver-top3"): ("--threshold balanced", "bal", BASE_TOP3_ENG, 8, 10),
    ("rel-stack", "user-engagement"): ("--n 500 --threshold balanced", "bal", BASE_TOP3_ENG, 4, 4),
}


def _tag(prefix: str, suffix: str) -> str:
    return "_".join(t for t in (prefix, suffix) if t)


def base_dir(ds: str, tk: str) -> str:
    pre = EXPLAIN[(ds, tk)][1]
    return f"{EX}/{ds}__{tk}" + (f"_{pre}" if pre else "")


def gent_dir(ds: str, tk: str) -> str:
    return f"{EX}/{ds}__{tk}_{_tag(EXPLAIN[(ds, tk)][1], 'gent')}"


def phase_repro() -> list[str]:
    lines = [f"official_rb1 {M}.official_eval --dataset rel-f1 --task driver-dnf --label rb1"]
    for ds, tk in TASKS:
        drop = DROP.get(ds, "")
        lines += [
            f"official_rb2 {M}.official_eval --dataset {ds} --task {tk} --label rb2{drop}",
            f"relarena {M}.eval_checkpoint --dataset {ds} --task {tk}{drop}",
            f"relarena {M}.run --variant C1 --dataset {ds} --task {tk} --seed 0",
            f"relarena {M}.run --variant D --dataset {ds} --task {tk} --seed 0",
        ]
    return lines


def phase_explain_links() -> list[str]:
    lines = []
    for ds, tk in EXPLAIN_TASKS:
        flags, pre, base, shards, _ = EXPLAIN[(ds, tk)]
        runs = [  # (explainers, tag)
            (base, pre),
            (PRES, _tag(pre, "pres")),
            (GENT, _tag(pre, "gent")),
        ]
        for explainers, tag in runs:
            for s in range(shards):
                cmd = f"relarena {M}.explain.run --dataset {ds} --task {tk}"
                cmd += f" {flags}" if flags else ""
                cmd += f" --explainers {explainers}" if explainers else ""
                cmd += f" --tag {tag}" if tag else ""
                cmd += f" --gnnexp-seeds 1,2 --shard {s} --num-shards {shards}"
                lines.append(cmd)
    return lines


def phase_explain_rows() -> list[str]:
    lines = []
    for ds, tk in EXPLAIN_TASKS:
        shards = EXPLAIN[(ds, tk)][4]
        lines += [f"relarena python analysis/oracle_subsets.py --dataset {ds} --task {tk} "
                  f"--dir {gent_dir(ds, tk)} --shard {s} --num-shards {shards}" for s in range(shards)]
    return lines


def phase_explain_routes() -> list[str]:
    lines = []
    for ds, tk in EXPLAIN_TASKS:
        shards, g = EXPLAIN[(ds, tk)][4], gent_dir(ds, tk)
        lines += [f"relarena python analysis/route_explain.py --dataset {ds} --task {tk} --dir {g} "
                  f"--rows-from {g}_oracle --shard {s} --num-shards {shards}" for s in range(shards)]
    return lines


def phase_explain_sets() -> list[str]:
    return [f"relarena python analysis/gnnexp_sets.py {gent_dir(ds, tk)}" for ds, tk in EXPLAIN_TASKS]


def phase_explain_compare() -> list[str]:
    lines = []
    for ds, tk in EXPLAIN_TASKS:
        b, g = base_dir(ds, tk), gent_dir(ds, tk)
        lines.append(f"relarena python analysis/route_compare.py --oracle {g}_oracle "
                     f"--typed {b}_pres,{b} --route {g}_route")
    return lines


def phase_stats() -> list[str]:
    tasks = ",".join(f"{ds}:{tk}" for ds, tk in TASKS)
    return [f"relarena {M}.explain.screen --dataset {ds} --task {tk}" for ds, tk in TASKS] + [
        f"relarena python analysis/db_stats.py --tasks {tasks} --out $RESULTS/db_stats.json"]


PHASES = {
    "repro": phase_repro,
    "explain_links": phase_explain_links,
    "explain_sets": phase_explain_sets,
    "explain_rows": phase_explain_rows,
    "explain_routes": phase_explain_routes,
    "explain_compare": phase_explain_compare,
    "stats": phase_stats,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PHASES:
        raise SystemExit(f"usage: manifest.py {{{'|'.join(PHASES)}}}")
    print("\n".join(PHASES[sys.argv[1]]()))
