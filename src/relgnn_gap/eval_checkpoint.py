"""Run B': score the released RelGNN checkpoint inside RelArena's pipeline (no training).

Builds RelArena's outer-split graph (DB censored at test_timestamp) with exactly
RelArena's materialization call (`relarena.models.relgnn.preprocessing._materialize`:
make_pkey_fkey_graph + its vendored GloVe embedder), except that the column types are
pinned to the ones the checkpoint was trained with (see pin_stypes.py) instead of a fresh
random `get_stype_proposal` draw. It then instantiates RelArena's *vendored*
RelGNN_Model with the authors' per-task config, loads the HF state_dict, and scores outer
val and test with RelArena's own loader + infer + evaluate_predictions.

The only key difference tolerated on load is `*.timestamp.fill_values`, a buffer that
pytorch-frame 0.3.0 added (0.2.3 checkpoints lack it). It is computed from the column
stats, so it keeps its freshly initialized value.

If B' ~= B, RelArena's graph construction / inference path is equivalent to the
official one once column types agree, and the remaining gap must come from
training/tuning.

Run in the relarena env:  python -m relgnn_gap.eval_checkpoint --dataset rel-f1 --task driver-dnf
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sample-seeds", default="42", help="comma list of neighbor-sampling seeds")
    ap.add_argument("--drop-relation", action="append", default=[],
                    help="drop checkpoint weights of edge types through this fkey column "
                         "(e.g. AcceptedAnswerId, removed from rel-stack in relbench 2.x); repeatable")
    args = ap.parse_args(argv)
    sample_seeds = [int(s) for s in args.sample_seeds.split(",")]
    suffix = "".join(f"_no{r}" for r in args.drop_relation)

    out = Path(args.out_root) / f"Bprime{suffix}" / f"{args.dataset}__{args.task}" / "checkpoint.csv"
    if out.exists() and not args.force:
        print(f"skip: {out} exists")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)

    import importlib.metadata
    import torch
    from torch_geometric.seed import seed_everything

    from relarena.models._shared.gnn.training import infer
    from relarena.models.relgnn.model import _make_loader
    from relarena_core.metrics import evaluate_predictions

    from relgnn_gap.explain.load import load_checkpoint_model

    seed_everything(42)  # the official eval script's seed (only sampling randomness)
    L = load_checkpoint_model(args.dataset, args.task, drop_relations=args.drop_relation)
    task, metric, outer, data = L.task, L.metric, L.outer, L.data
    model, loader_cfg, device, clamp, load_ok = L.model, L.loader_cfg, L.device, L.clamp, L.load_ok

    row = {
        "variant": f"Bprime{suffix}", "dataset": args.dataset, "task": args.task,
        **L.info,
        "relbench_version": importlib.metadata.version("relbench"),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    rows = []
    if load_ok:
        # Neighbor sampling is random, so score under several sampling seeds; the first
        # (42, the official script's) is the headline number in checkpoint.csv.
        for sample_seed in sample_seeds:
            r = dict(row, sample_seed=sample_seed)
            seed_everything(sample_seed)
            for split_name, table, target in [
                ("val", outer.val_table, outer.val_table),
                ("test", outer.eval_table, None),
            ]:
                loader = _make_loader(
                    data, table, task,
                    num_neighbors=loader_cfg["num_neighbors"],
                    subgraph_type=loader_cfg["subgraph_type"],
                    batch_size=loader_cfg["batch_size"],
                    shuffle=False,
                )
                pred = infer(model, loader, task, device, clamp)
                m = evaluate_predictions(task, pred, target, metric)
                r[f"{split_name}_score"] = float(m[metric.__name__])
                r[f"{split_name}_pred_mean"] = float(pred.mean())
            print(f"[B'] sample_seed={sample_seed} val={r['val_score']:.4f} test={r['test_score']:.4f}")
            rows.append(r)
    else:
        rows.append(row)
    pd.DataFrame(rows[:1]).to_csv(out, index=False)
    if len(rows) > 1:
        pd.DataFrame(rows).to_csv(out.with_name("checkpoint_seeds.csv"), index=False)
        t = pd.Series([r["test_score"] for r in rows])
        print(f"[B'] test over {len(rows)} sampling seeds: {t.mean():.4f} ± {t.std():.4f}")
    print(f"[B'] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
