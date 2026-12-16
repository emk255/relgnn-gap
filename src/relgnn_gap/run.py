"""Train RelGNN inside RelArena (Table 1, "Trained by us" columns) and write its CSV.

Variants:
  C1  relgnn-es on the authors' per-task config (RelArena keeps batch size at 512)
  D   relgnn-es with RelArena's search: the default config plus --n-trials sampled
      configs, selected by validation score ("Search tuned" = selected row,
      "Search default" = config_tag == "default")

Output: $RESULTS/<variant>/<dataset>__<task>/seed<k>.csv (skipped if present).
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path


def _meta(args: argparse.Namespace) -> dict:
    import importlib.metadata
    import torch

    import subprocess

    repo = Path(__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    return {
        "variant": args.variant,
        "tag": args.tag or "",
        "code_sha": sha or "unknown",
        "relbench_version": importlib.metadata.version("relbench"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["D", "C1"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="comma list; runs each in this process")
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--tag", default=None, help="suffix for the output file")
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]

    from relarena import discover_models

    discover_models()
    from relarena.results import summary_to_dataframe
    from relarena.runner import run_experiment
    from relarena_core.registry import registry
    from relarena_core.search_space import SearchSpace

    from relgnn_gap.configs import relarena_config

    model = "relgnn-es"
    search_space, n_trials = None, args.n_trials
    if args.variant == "C1":
        cfg = relarena_config(args.dataset, args.task)
        search_space, n_trials = SearchSpace(default_overrides=cfg), 0

    for seed in seeds:
        stem = f"seed{seed}" + (f"_{args.tag}" if args.tag else "")
        out = Path(args.out_root) / args.variant / f"{args.dataset}__{args.task}" / f"{stem}.csv"
        if out.exists() and not args.force:
            print(f"skip: {out} exists")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[run] variant={args.variant} model={model} {args.dataset}/{args.task} "
              f"seed={seed} n_trials={n_trials} tag={args.tag}", flush=True)
        t0 = time.time()
        summary = run_experiment(
            registry.get(model),
            args.dataset,
            args.task,
            search_space=search_space,
            seed=seed,
            n_trials=n_trials,
            cache_dir=os.environ.get("RELARENA_CACHE_DIR"),
            cache_predictions=False,
        )
        df = summary_to_dataframe(summary)
        for k, v in _meta(args).items():
            df[k] = v
        df["wall_time_s"] = time.time() - t0
        tmp = out.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        tmp.rename(out)
        sel = df[df["selected"]] if "selected" in df else df
        print(sel[["config_tag", "val_score", "test_score"]].to_string(index=False))
        print(f"[run] wrote {out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
