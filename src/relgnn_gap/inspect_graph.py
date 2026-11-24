"""Print the column stypes RelArena's cached RelGNN graphs were built with (inner and outer).

Reads the existing cache only (on_miss="raise"); never builds.

  python -m relgnn_gap.inspect_graph --dataset rel-stack --task user-badge [--tables posts votes]
"""

from __future__ import annotations

import argparse
import os


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--tables", nargs="*", default=None)
    a = ap.parse_args(argv)

    from relarena.dataset import RelBenchDatasetTask
    from relarena.models.relgnn.preprocessing import load_graph
    from relarena_core.cache import resolve_cache_config

    cache = resolve_cache_config(os.environ["RELARENA_CACHE_DIR"], on_miss="raise")
    source = RelBenchDatasetTask(a.dataset, a.task, download=True)
    for phase, split in (("inner", source.inner_split()), ("outer", source.outer_split())):
        data, _ = load_graph(split.db_state, cache, source.run_identity(phase))
        for t in a.tables or data.node_types:
            cols = {s.value: list(c) for s, c in data[t].tf.col_names_dict.items()}
            print(f"[{phase}] {t}: {cols}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
