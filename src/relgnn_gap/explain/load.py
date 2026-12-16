"""Load a released RelGNN checkpoint on RelArena's outer-split graph.

This is the setup of B' (`relgnn_gap.eval_checkpoint`), factored out so explainers reuse
exactly the validated model: RelArena's outer split (DB censored at test_timestamp), the
graph built with RelArena's materialization call but with column types pinned to the
checkpoint's (`pin_stypes.py`), RelArena's vendored `RelGNN_Model` with the authors' config,
and the HF state dict. Validated: driver-dnf test 0.7487, user-badge (AcceptedAnswerId
weights dropped) 0.8887.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Loaded:
    dataset: str
    task_name: str
    source: Any            # relarena RelBenchDatasetTask
    task: Any              # relbench EntityTask
    metric: Any
    outer: Any             # OuterSplit: db_state, train_table, val_table, eval_table (masked)
    data: Any              # HeteroData with TensorFrames
    col_stats: dict
    model: Any             # RelGNN_Model (eval mode, weights loaded if load_ok)
    model_cfg: dict
    loader_cfg: dict
    device: Any
    clamp: Any
    pin_report: dict
    load_ok: bool
    info: dict = field(default_factory=dict)


def load_checkpoint_model(dataset: str, task_name: str, *, drop_relations=(), verbose: bool = True,
                          graph_root: str | Path | None = None) -> Loaded:
    import torch
    from huggingface_hub import hf_hub_download

    from relarena.dataset import RelBenchDatasetTask
    from relarena.models._shared.gnn._vendor.gnn import GloveTextEmbedding
    from relarena.models._shared.gnn.training import default_device, task_setup
    from relarena.models.relgnn._vendor.atomic_routes import get_atomic_routes
    from relarena.models.relgnn._vendor.model import RelGNN_Model
    from relarena.models.relgnn.preprocessing import _TEXT_EMBED_BATCH_SIZE
    from relbench.modeling.graph import make_pkey_fkey_graph
    from torch_frame.config.text_embedder import TextEmbedderConfig

    from relgnn_gap.configs import author_config
    from relgnn_gap.pin_stypes import pin_for_checkpoint, summarize, to_stype_dict

    log = print if verbose else (lambda *a, **k: None)
    model_cfg, loader_cfg = author_config(dataset, task_name)
    source = RelBenchDatasetTask(dataset, task_name, download=True)
    task = source.task
    outer = source.outer_split()

    root = Path(graph_root) if graph_root else Path(os.environ["SCR"]) / "bprime_graph"
    graph_dir = root / f"{dataset}__{task_name}"
    pinned, report = pin_for_checkpoint(dataset, task_name, outer.db_state, graph_dir / "stypes.json")
    log("[load] pinned stypes:\n" + summarize(report), flush=True)
    # Same call as relarena.models.relgnn.preprocessing._materialize, with pinned types.
    data, col_stats = make_pkey_fkey_graph(
        outer.db_state,
        col_to_stype_dict=to_stype_dict(pinned),
        text_embedder_cfg=TextEmbedderConfig(
            text_embedder=GloveTextEmbedding(device="cpu"), batch_size=_TEXT_EMBED_BATCH_SIZE
        ),
        cache_dir=str(graph_dir / "materialized"),
    )

    out_channels, _, clamp = task_setup(task, outer.train_table)
    device = default_device()
    model = RelGNN_Model(
        data,
        col_stats,
        out_channels=out_channels,
        norm="batch_norm",
        atomic_routes=get_atomic_routes(data.edge_types),
        **model_cfg,
    ).to(device)

    ckpt = hf_hub_download(repo_id="tianlangchen/RelGNN", filename=f"{dataset}_{task_name}.pth")
    state = torch.load(ckpt, map_location=device)
    dropped = [k for k in state if any(f"_{r}___" in k for r in drop_relations)]
    for k in dropped:
        del state[k]
    if dropped:
        log(f"[load] dropped {len(dropped)} checkpoint tensors for relations {list(drop_relations)}")
    own = model.state_dict()
    benign = sorted(k for k in set(own) - set(state) if k.endswith(".timestamp.fill_values"))
    missing = sorted(set(own) - set(state) - set(benign))
    unexpected = sorted(set(state) - set(own))
    shape_mismatch = sorted(k for k in set(own) & set(state) if own[k].shape != state[k].shape)
    load_ok = not (missing or unexpected or shape_mismatch)
    # Column order check: the model's freshly computed numerical means must equal the
    # checkpoint's buffers elementwise, or per-column weights would be misaligned.
    mean_keys = [k for k in state if k.endswith(".numerical.mean") and k in own
                 and own[k].shape == state[k].shape]
    mean_diff = max((float((own[k].cpu() - state[k].cpu()).abs().max()) for k in mean_keys),
                    default=0.0)
    log(f"[load] state_dict keys: model={len(own)} ckpt={len(state)} missing={len(missing)} "
        f"benign_missing(fill_values)={len(benign)} unexpected={len(unexpected)} "
        f"shape_mismatch={len(shape_mismatch)} max|numerical.mean diff|={mean_diff:.2e}")
    for name, ks in [("missing", missing), ("unexpected", unexpected), ("shape", shape_mismatch)]:
        for k in ks[:20]:
            extra = f" model={tuple(own[k].shape)} ckpt={tuple(state[k].shape)}" if name == "shape" else ""
            log(f"   {name}: {k}{extra}")
    if load_ok:
        result = model.load_state_dict(state, strict=False)
        assert set(result.missing_keys) == set(benign) and not result.unexpected_keys, result
    model.eval()

    info = {
        "dropped_relations": ",".join(drop_relations), "n_dropped_tensors": len(dropped),
        "load_ok": load_ok, "n_missing": len(missing), "n_unexpected": len(unexpected),
        "n_shape_mismatch": len(shape_mismatch), "n_benign_missing": len(benign),
        "max_numerical_mean_diff": mean_diff,
        "stypes_changed_vs_modal": sum(len(r.get("changed_vs_modal") or {})
                                       for r in report["tables"].values()),
    }
    return Loaded(dataset, task_name, source, task, source.metric, outer, data, col_stats, model,
                  model_cfg, loader_cfg, device, clamp, report, load_ok, info)


# The rel-stack checkpoints were trained on relbench 1.1.0, where posts.AcceptedAnswerId is a
# foreign key; relbench 2.x drops that column (time leakage), so its edge-type weights are removed.
DROP_RELATIONS = {("rel-stack", "user-badge"): ("AcceptedAnswerId",),
                  ("rel-stack", "user-engagement"): ("AcceptedAnswerId",)}
