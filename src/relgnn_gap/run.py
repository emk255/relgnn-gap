"""Run one RelArena experiment for the gap decomposition and write its CSV.

Variants:
  D      stock relgnn-es, RelArena's registered search space, --n-trials (default 10)
  C1     stock relgnn-es, authors' per-task config only (batch fixed at 512)
  C2     relgnn-es-patched, authors' per-task config incl. batch_size
  FIXED  stock or patched relgnn-es on a config given by --config-json (E refit)
  DIAG   relgnn-es-patched with --config-json or the RelArena default, per-epoch log

Output: $RESULTS/<variant>/<dataset>__<task>/seed<k>[_tag].csv (skipped if present).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path


def _meta(args: argparse.Namespace) -> dict:
    import importlib.metadata
    import torch

    sha_file = Path(__file__).resolve().parents[2] / ".gitsha"
    return {
        "variant": args.variant,
        "tag": args.tag or "",
        "code_sha": sha_file.read_text().strip() if sha_file.exists() else "unknown",
        "relbench_version": importlib.metadata.version("relbench"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["D", "C1", "C2", "FIXED", "DIAG"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="comma list; runs each in this process")
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--config-json", default=None, help="config dict (JSON) for FIXED/DIAG")
    ap.add_argument("--patched", action="store_true", help="FIXED: use relgnn-es-patched")
    ap.add_argument("--diag", action="store_true", help="write per-epoch .diag.jsonl (patched)")
    ap.add_argument("--tag", default=None, help="suffix for the output file")
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]

    from relarena import discover_models

    discover_models()
    import relgnn_gap.relgnn_patched  # noqa: F401  (registers relgnn-es-patched)
    from relarena.results import summary_to_dataframe
    from relarena.runner import run_experiment
    from relarena_core.registry import registry
    from relarena_core.search_space import SearchSpace

    from relgnn_gap.configs import relarena_config

    search_space = None
    n_trials = args.n_trials
    model = "relgnn-es"
    diag = args.diag or args.variant == "DIAG"
    if args.variant in ("C1", "C2"):
        cfg = relarena_config(args.dataset, args.task, with_batch_size=args.variant == "C2")
        model = "relgnn-es-patched" if args.variant == "C2" else "relgnn-es"
        search_space, n_trials = SearchSpace(default_overrides=cfg), 0
    elif args.variant in ("FIXED", "DIAG"):
        if args.config_json:
            cfg = json.loads(args.config_json)
        else:
            from relarena.models.relgnn.model import _DEFAULT_CONFIG

            cfg = dict(_DEFAULT_CONFIG)
        model = "relgnn-es-patched" if (args.patched or diag) else "relgnn-es"
        search_space, n_trials = SearchSpace(default_overrides=cfg), 0

    for seed in seeds:
        stem = f"seed{seed}" + (f"_{args.tag}" if args.tag else "")
        out = Path(args.out_root) / args.variant / f"{args.dataset}__{args.task}" / f"{stem}.csv"
        if out.exists() and not args.force:
            print(f"skip: {out} exists")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if diag:
            diag_path = out.with_suffix(".diag.jsonl")
            diag_path.unlink(missing_ok=True)
            os.environ["RELGNN_GAP_DIAG"] = str(diag_path)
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
