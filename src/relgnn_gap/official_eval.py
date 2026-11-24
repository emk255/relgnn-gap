"""Run B (and B_rb1): the official RelGNN eval script on its released checkpoint.

Wraps snap-stanford/RelGNN `examples/relgnn_task_node.py` unchanged (run from its own
directory, exactly as the README says), parses "Test metric: <x>", and writes a CSV.
Which relbench version is used is decided by the env this runs in (rb1 = 1.1.0,
rb2 = 2.1.2), and recorded in the output.

python -m relgnn_gap.official_eval --dataset rel-f1 --task driver-dnf --label rb2
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--label", required=True, help="rb1 or rb2 (output subdir)")
    ap.add_argument("--repo", default=os.path.expandvars("$CODE/third_party/RelGNN"))
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--drop-relation", action="append", default=[],
                    help="drop checkpoint weights of edge types through this fkey column "
                         "(e.g. AcceptedAnswerId, removed from rel-stack in relbench 2.x); repeatable")
    args = ap.parse_args(argv)
    suffix = "".join(f"_no{r}" for r in args.drop_relation)

    out = (Path(args.out_root) / f"B_{args.label}{suffix}" / f"{args.dataset}__{args.task}"
           / "checkpoint.csv")
    if out.exists() and not args.force:
        print(f"skip: {out} exists")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)

    import importlib.metadata
    import torch

    scr = os.environ["SCR"]
    # Per-task cache with column types pinned to the checkpoint's (see pin_stypes.py).
    # The script loads {cache_dir}/{dataset}/stypes.json when present instead of drawing
    # a fresh random proposal; the materialized graph cache sits next to it, so a
    # per-task dir keeps it consistent with that task's pinned types.
    cache_dir = Path(f"{scr}/official_cache/{args.label}_pinned/{args.dataset}__{args.task}")
    from relbench.datasets import get_dataset

    from relgnn_gap.pin_stypes import pin_for_checkpoint, summarize

    # rb1: relbench 1.1.0's pinned zip hashes no longer match the server (task zips for
    # every dataset, the rel-stack DB zip too), so the DB and task tables are prefetched
    # on the login node (downloaded, or rebuilt from the raw dump with 1.1.0's own
    # make_db) and nothing is downloaded here.
    db = get_dataset(args.dataset, download=args.label != "rb1").get_db()  # what the script builds from
    _, report = pin_for_checkpoint(args.dataset, args.task, db,
                                   cache_dir / args.dataset / "stypes.json")
    print("[B] pinned stypes:\n" + summarize(report), flush=True)
    ckpt_dir = Path(f"{scr}/relgnn_checkpoints")
    if args.drop_relation:
        # The script loads <checkpoint_dir>/<ds>_<task>.pth strictly when it exists, so
        # hand it a filtered copy without the dropped edge types' weights.
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(repo_id="tianlangchen/RelGNN",
                              filename=f"{args.dataset}_{args.task}.pth")
        state = torch.load(src, map_location="cpu")
        drop = [k for k in state if any(f"_{r}___" in k for r in args.drop_relation)]
        for k in drop:
            del state[k]
        ckpt_dir = Path(f"{scr}/relgnn_checkpoints_filtered/{suffix.lstrip('_')}")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, ckpt_dir / f"{args.dataset}_{args.task}.pth")
        print(f"[B] dropped {len(drop)} checkpoint tensors for relations {args.drop_relation}", flush=True)
    script_args = [
        "--dataset", args.dataset, "--task", args.task,
        "--cache_dir", str(cache_dir),
        "--checkpoint_dir", str(ckpt_dir),
    ]
    if args.label == "rb1":
        launcher = (
            "import runpy, sys, relbench.tasks as T, relbench.datasets as D; "
            "T.download_task = lambda *a, **k: None; "
            "D.download_dataset = lambda *a, **k: None; "
            f"sys.argv = ['relgnn_task_node.py'] + {script_args!r}; "
            "runpy.run_path('relgnn_task_node.py', run_name='__main__')"
        )
        cmd = [sys.executable, "-c", launcher]
    else:
        cmd = [sys.executable, "relgnn_task_node.py", *script_args]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=Path(args.repo) / "examples", capture_output=True, text=True)
    sys.stdout.write(proc.stdout[-4000:])
    sys.stderr.write(proc.stderr[-4000:])
    m = re.search(r"Test metric:\s*([0-9.eE+-]+)", proc.stdout)
    row = {
        "variant": f"B_{args.label}{suffix}", "dataset": args.dataset, "task": args.task,
        "dropped_relations": ",".join(args.drop_relation),
        "test_score": float(m.group(1)) if m else "",
        "returncode": proc.returncode, "relbench_version": importlib.metadata.version("relbench"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "wall_time_s": time.time() - t0,
    }
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(f"[B] {row}")
    return 0 if m else 1


if __name__ == "__main__":
    sys.exit(main())
