"""Edge and column masks wired into RelGNN.

Edge masks. RelGNN's layers are keyed by atomic *routes*, not edge types:
  ("dim-dim", src, rel, dst)                       -> RelGNNConv (a TransformerConv) on (src, rel, dst)
  ("dim-fact-dim", fact, f2p_q, dim_q, dim_v, rev_f2p_v, fact)
      -> RelGNNConv.aggr_conv (SAGEConv) on (dim_v, rev_f2p_v, fact), then
         RelGNNConv itself (TransformerConv attention) on (fact, f2p_q, dim_q)
So one edge type can feed several modules (several routes, every layer), and one route
module holds two edge types. PyG's `set_masks`/`set_hetero_masks` walk `.modules()` or key on
'__'-joined edge types, which would put the attention mask on the child SAGEConv as well. We
instead set PyG's explain-hook attributes (`explain`, `_edge_mask`, `_loop_mask`,
`_apply_sigmoid`, see MessagePassing.explain_message) on exactly the module that consumes each
edge type. Every module of an edge type shares one mask tensor, so a mask is per edge
instance, shared across routes and layers (as in GNNExplainer).

Column masks. torch_frame's ResNet starts with `x, names = self.encoder(tf)` (per-column
embeddings [N, n_cols, C]). A forward hook on each table's StypeWiseFeatureEncoder scales
column j by mask[j], giving one mask per (table, column).

Hard edge removal (for fidelity) drops columns from edge_index but keeps every edge-type key
(possibly empty): with simplified_MP=False a node type that receives no messages would
otherwise vanish from x_dict.
"""

from __future__ import annotations

import contextlib
import copy
from collections import defaultdict

import torch
from torch_geometric.nn.conv import MessagePassing


def edge_type_modules(model) -> dict[tuple, list[MessagePassing]]:
    """edge type -> every MessagePassing module (all layers, all routes) that consumes it."""
    out: dict[tuple, list[MessagePassing]] = defaultdict(list)
    for layer in model.gnn.convs:
        for route, conv in layer.convs.items():
            if route[0] == "dim-dim":
                out[tuple(route[1:4])].append(conv)
            elif route[0] == "dim-fact-dim":
                out[tuple(route[1:4])].append(conv)            # attention edges
                out[tuple(route[4:7])].append(conv.aggr_conv)  # aggregation edges
            else:
                raise ValueError(f"unknown route {route}")
    return dict(out)


def _all_mp(model):
    return [m for m in model.modules() if isinstance(m, MessagePassing)]


def _clear(model) -> None:
    for m in _all_mp(model):
        m.explain = None
        # a Parameter assigned to `_edge_mask` gets registered in `_parameters`; drop it so the
        # module neither keeps it nor refuses a plain tensor next time
        m._parameters.pop("_edge_mask", None)
        m._edge_mask = None
        m._loop_mask = None
        m._apply_sigmoid = True


@contextlib.contextmanager
def soft_edge_masks(model, masks: dict[tuple, torch.Tensor], batch, *, apply_sigmoid: bool):
    """Multiply each edge's message by its mask (or sigmoid of it) inside this context.

    Edge types with no entry in `masks` get an all-ones mask (unchanged messages)."""
    mods = edge_type_modules(model)
    dev = next(model.parameters()).device
    try:
        _clear(model)
        for et, ms in mods.items():
            n = batch[et].edge_index.size(1) if et in batch.edge_types else 0
            m = masks.get(et)
            if m is None:
                m = torch.full((n,), 1e4 if apply_sigmoid else 1.0, device=dev)
            elif isinstance(m, torch.nn.Parameter):
                m = m.view(-1)  # plain tensor view: not registered on the module, grads still flow
            assert m.numel() == n, (et, m.numel(), n)
            loop = torch.ones(n, dtype=torch.bool, device=m.device)
            for mp in ms:
                mp.explain = True
                mp._edge_mask = m
                mp._loop_mask = loop
                mp._apply_sigmoid = apply_sigmoid
        yield
    finally:
        _clear(model)


def keep_edges(batch, keep: dict[tuple, torch.Tensor]):
    """Shallow copy of `batch` keeping only edges where keep[et] is True (all kept if absent)."""
    b = copy.copy(batch)
    for et in batch.edge_types:
        if et in keep:
            b[et].edge_index = batch[et].edge_index[:, keep[et]]
    return b


@contextlib.contextmanager
def column_masks(model, masks: dict[str, torch.Tensor], *, apply_sigmoid: bool):
    """Scale per-column embeddings of each table by its mask (tables absent: unchanged)."""
    handles = []

    def make_hook(m):
        def hook(_mod, _inp, out):
            x, names = out
            w = m.sigmoid() if apply_sigmoid else m
            return x * w.view(1, -1, 1), names
        return hook

    try:
        for nt, m in masks.items():
            enc = model.encoder.encoders[nt].encoder
            handles.append(enc.register_forward_hook(make_hook(m)))
        yield
    finally:
        for h in handles:
            h.remove()


def column_names(model, batch, entity: str) -> dict[str, list[str]]:
    """Column order of each table's per-column embeddings (as the encoder emits them)."""
    names: dict[str, list[str]] = {}
    handles = []
    for nt in batch.node_types:
        enc = model.encoder.encoders[nt].encoder

        def hook(_mod, _inp, out, nt=nt):
            names[nt] = list(out[1])
        handles.append(enc.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(batch, entity)
    finally:
        for h in handles:
            h.remove()
    return names


@contextlib.contextmanager
def scaled_gnn_input(model, scale: dict[str, torch.Tensor]):
    """Replace x_dict entering model.gnn by x_dict[nt] * scale[nt] (for gradients / IG).

    `scale[nt]` broadcasts against [N_nt, C]; it is the leaf to differentiate."""
    store = {}

    def pre_hook(_mod, args):
        x_dict, *rest = args
        store["x"] = {k: v.detach() for k, v in x_dict.items()}
        new = {k: (v * scale[k] if k in scale else v) for k, v in x_dict.items()}
        return (new, *rest)

    h = model.gnn.register_forward_pre_hook(pre_hook)
    try:
        yield store
    finally:
        h.remove()


@contextlib.contextmanager
def scaled_columns(model, scale: dict[str, torch.Tensor]):
    """Per-column embeddings of table nt multiplied by scale[nt] (shape broadcasting to [N, n_cols, C])."""
    handles, store = [], {}

    def make_hook(nt):
        def hook(_mod, _inp, out):
            x, names = out
            store[nt] = x.detach()
            return x * scale[nt], names
        return hook

    try:
        for nt in scale:
            handles.append(model.encoder.encoders[nt].encoder.register_forward_hook(make_hook(nt)))
        yield store
    finally:
        for h in handles:
            h.remove()


def logit(model, batch, entity: str) -> torch.Tensor:
    """Scalar logit of the (single) seed entity."""
    return model(batch, entity).view(-1)[0]


def used_edge_types(model, batch) -> list[tuple]:
    """Edge types present in the batch with at least one edge and consumed by some module."""
    mods = edge_type_modules(model)
    return [et for et in batch.edge_types if et in mods and batch[et].edge_index.size(1) > 0]
