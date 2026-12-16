"""Per-entity computation subgraphs: choose which test rows to explain, sample each one's
neighborhood once, and store it compactly so every explainer and metric sees the same graph.

RelGNN predicts from a temporal NeighborLoader sample (2 hops, [n, n/2] neighbors per edge
type), which is random. A stored subgraph is the sampled node ids, times, disjoint-batch
vectors and edge indices; its TensorFrames are rebuilt by indexing the full graph's frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def labelled_table(L, split: str):
    """The relbench task table for `split` with its target column (test labels unmasked)."""
    return L.task.get_table(split, mask_input_cols=False)


def subset_table(table, rows: np.ndarray):
    from relbench.base import Table

    return Table(
        df=table.df.iloc[np.asarray(rows)].reset_index(drop=True),
        fkey_col_to_pkey_table=table.fkey_col_to_pkey_table,
        pkey_col=table.pkey_col,
        time_col=table.time_col,
    )


def loader(L, table, batch_size: int):
    from relarena.models.relgnn.model import _make_loader

    return _make_loader(
        L.data, table, L.task,
        num_neighbors=L.loader_cfg["num_neighbors"],
        subgraph_type=L.loader_cfg["subgraph_type"],
        batch_size=batch_size,
        shuffle=False,
    )


@torch.no_grad()
def predict(L, table, batch_size: int | None = None) -> np.ndarray:
    """Batched probabilities, exactly as B' scores a split."""
    from relarena.models._shared.gnn.training import infer

    return infer(L.model, loader(L, table, batch_size or L.loader_cfg["batch_size"]),
                 L.task, L.device, L.clamp)


def f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Probability threshold maximizing F1 (positives are rare, so 0.5 is not meaningful)."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def balanced_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Probability threshold maximizing balanced accuracy (Youden's J = TPR - FPR)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, p)
    return float(min(thr[int(np.argmax(tpr - fpr))], 1.0))


def threshold(y: np.ndarray, p: np.ndarray, kind: str) -> float:
    return {"f1": f1_threshold, "balanced": balanced_threshold}[kind](y, p)


def outcome(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    return np.where(yhat == 1, np.where(y == 1, "TP", "FP"), np.where(y == 1, "FN", "TN"))


def select_rows(y: np.ndarray, p: np.ndarray, tau: float, n: int | None, seed: int = 0) -> np.ndarray:
    """All rows if n is None, else up to n rows stratified equally over TP/FP/TN/FN."""
    idx = np.arange(len(y))
    if n is None or n >= len(y):
        return idx
    rng = np.random.default_rng(seed)
    out = outcome(y, (p >= tau).astype(int))
    per = n // 4
    picks = [rng.choice(idx[out == o], size=min(per, int((out == o).sum())), replace=False)
             for o in ("TP", "FP", "TN", "FN")]
    return np.sort(np.concatenate(picks))


def strip(batch, entity: str) -> dict[str, Any]:
    """Compact, CPU copy of a sampled batch without its TensorFrames."""
    nodes = {}
    for nt in batch.node_types:
        st = batch[nt]
        rec = {"n_id": st.n_id.cpu()}
        if "time" in st:
            rec["time"] = st.time.cpu()
        if "batch" in st:
            rec["batch"] = st.batch.cpu()
        nodes[nt] = rec
    meta = {
        "nodes": nodes,
        "edges": {et: batch[et].edge_index.cpu() for et in batch.edge_types},
        "seed_time": batch[entity].seed_time.cpu(),
        "input_id": batch[entity].input_id.cpu(),
    }
    if "y" in batch[entity]:
        meta["y"] = batch[entity].y.cpu()
    return meta


def restore(L, meta: dict[str, Any], device=None):
    """Rebuild the batch HeteroData the model consumes from a stripped subgraph."""
    from torch_geometric.data import HeteroData

    device = device or L.device
    entity = L.task.entity_table
    b = HeteroData()
    for nt, rec in meta["nodes"].items():
        n_id = rec["n_id"]
        b[nt].tf = L.data[nt].tf[n_id]
        b[nt].n_id = n_id
        if "time" in rec:
            b[nt].time = rec["time"]
        if "batch" in rec:
            b[nt].batch = rec["batch"]
    for et, ei in meta["edges"].items():
        b[et].edge_index = ei
    b[entity].seed_time = meta["seed_time"]
    b[entity].input_id = meta["input_id"]
    b[entity].batch_size = int(meta["seed_time"].numel())
    if "y" in meta:
        b[entity].y = meta["y"]
    return b.to(device)


def sample_subgraphs(L, table, rows: np.ndarray, seed: int):
    """Yield (row, batch) with one sampled subgraph per selected row (batch_size=1)."""
    from torch_geometric.seed import seed_everything

    seed_everything(seed)
    sub = subset_table(table, rows)
    for r, batch in zip(rows, loader(L, sub, batch_size=1)):
        yield int(r), batch.to(L.device)


def link_index(batch, ets) -> tuple[dict[tuple, torch.Tensor], int]:
    """Map every directed edge to a foreign-key link id: (A, f2p_x, B)[a, b] and
    (B, rev_f2p_x, A)[b, a] are the same link (row a references row b)."""
    keys: dict[tuple, int] = {}
    out = {}
    for et in ets:
        s, rel, d = et
        ei = batch[et].edge_index.cpu()
        if rel.startswith("rev_"):
            canon, a, b = (d, rel[4:], s), ei[1], ei[0]
        else:
            canon, a, b = (s, rel, d), ei[0], ei[1]
        ids = torch.empty(ei.size(1), dtype=torch.long)
        for j, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
            ids[j] = keys.setdefault((canon, x, y), len(keys))
        out[et] = ids
    return out, len(keys)


def n_edges(batch) -> int:
    return int(sum(batch[et].edge_index.size(1) for et in batch.edge_types))
