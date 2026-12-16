"""Explainers for one entity's computation subgraph.

Each returns an `Explanation`: an importance score per edge instance of every used edge type
(higher = more important) and, where the method gives one, a score per (table, column).

  random        uniform scores (baseline)
  distance      1 / (1 + hop distance of the edge from the seed), hops on the undirected subgraph
  saliency      |d logit / d h| summed over channels for each node embedding h entering the GNN
                (after the table encoders and time encoding), edge = src + dst (GraphFramEx's
                node->edge rule); columns: |d logit / d e| summed over rows and channels for
                each per-column embedding e
  ig            integrated gradients from a zero baseline (32 steps) at the same two points,
                |sum of attributions| per node / per column
  occlusion     |p - p(without edge e)| for every edge (one forward per edge)
  gnnexplainer  PyG's GNNExplainer objective: BCE-with-logits toward the target label on the
                soft-masked graph + edge_size * sum(m) + edge_ent * mean H(m) (+ column masks:
                feat_size * mean(m_c) + feat_ent * mean H(m_c)); Adam, lr 0.01; masks are
                sigmoid(parameters); only entries that receive gradient are regularized
  gnnexplainer_basic   the same, edge masks only
  gnnexplainer_global(_basic)   the same with the edge entropy averaged over all edges, not per type
  gnnexplainer_pres   edge masks only, BCE toward the model's own full-graph probability (preserve
                      the prediction, no reward for overshoot) instead of toward the label
  gnnexplainer_pres_tied    the same with one parameter per FK link (both directions tied)
  gnnexplainer_pres_global  gnnexplainer_pres with the global edge entropy
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from relgnn_gap.explain import masks as M


@dataclass
class Explanation:
    edge: dict[tuple, torch.Tensor]            # et -> [E_et] scores (cpu)
    col: dict[str, torch.Tensor] | None        # table -> [n_cols] scores (cpu)
    seconds: float
    info: dict | None = None


def _cpu(d):
    return None if d is None else {k: v.detach().float().cpu() for k, v in d.items()}


def node_to_edge(batch, node_scores: dict[str, torch.Tensor], ets) -> dict[tuple, torch.Tensor]:
    out = {}
    for et in ets:
        s, _, d = et
        ei = batch[et].edge_index
        out[et] = node_scores[s][ei[0]] + node_scores[d][ei[1]]
    return out


def hop_distance(batch, entity: str) -> dict[str, torch.Tensor]:
    """Hops from the seed (row 0 of the entity table) on the undirected subgraph."""
    INF = 10 ** 9
    dist = {nt: torch.full((batch[nt].num_nodes,), INF, dtype=torch.long, device=batch[entity].seed_time.device)
            for nt in batch.node_types}
    dist[entity][0] = 0
    frontier = {entity: torch.tensor([0], device=dist[entity].device)}
    h = 0
    while frontier:
        h += 1
        nxt: dict[str, list] = {}
        for et in batch.edge_types:
            s, _, d = et
            ei = batch[et].edge_index
            if ei.numel() == 0:
                continue
            for a, b, ia, ib in ((s, d, 0, 1), (d, s, 1, 0)):
                if a not in frontier:
                    continue
                hit = torch.isin(ei[ia], frontier[a])
                cand = ei[ib][hit]
                cand = cand[dist[b][cand] == INF]
                if cand.numel():
                    dist[b][cand] = h
                    nxt.setdefault(b, []).append(cand)
        frontier = {k: torch.unique(torch.cat(v)) for k, v in nxt.items()}
    return dist


def explain_random(model, batch, entity, ets, names, *, seed: int = 0, **_) -> Explanation:
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    edge = {et: torch.rand(batch[et].edge_index.size(1), generator=g) for et in ets}
    col = {nt: torch.rand(len(c), generator=g) for nt, c in names.items()}
    return Explanation(edge, col, time.time() - t0)


def explain_distance(model, batch, entity, ets, names, **_) -> Explanation:
    t0 = time.time()
    dist = hop_distance(batch, entity)
    edge = {}
    for et in ets:
        s, _, d = et
        ei = batch[et].edge_index
        h = torch.minimum(dist[s][ei[0]], dist[d][ei[1]]).float()
        edge[et] = 1.0 / (1.0 + h)
    return Explanation(_cpu(edge), None, time.time() - t0)


def _node_grads(model, batch, entity, alpha: float = 1.0):
    """Gradient of the logit w.r.t. each node embedding entering the GNN (scaled by alpha)."""
    leaves = {}

    def pre_hook(_mod, args):
        x_dict, *rest = args
        new = {}
        for k, v in x_dict.items():
            z = (alpha * v.detach()).requires_grad_(True)
            leaves[k] = (z, v.detach())
            new[k] = z
        return (new, *rest)

    h = model.gnn.register_forward_pre_hook(pre_hook)
    try:
        M.logit(model, batch, entity).backward()
    finally:
        h.remove()
    return {k: (z.grad if z.grad is not None else torch.zeros_like(z), x) for k, (z, x) in leaves.items()}


def _col_grads(model, batch, entity, names, alpha: float = 1.0):
    """Gradient of the logit w.r.t. each table's per-column embeddings [N, n_cols, C]."""
    leaves, handles = {}, []

    def make(nt):
        def hook(_mod, _inp, out):
            x, nm = out
            z = (alpha * x.detach()).requires_grad_(True)
            leaves[nt] = (z, x.detach())
            return z, nm
        return hook

    for nt in names:
        handles.append(model.encoder.encoders[nt].encoder.register_forward_hook(make(nt)))
    try:
        M.logit(model, batch, entity).backward()
    finally:
        for hd in handles:
            hd.remove()
    return {k: (z.grad if z.grad is not None else torch.zeros_like(z), x) for k, (z, x) in leaves.items()}


def explain_saliency(model, batch, entity, ets, names, **_) -> Explanation:
    t0 = time.time()
    g = _node_grads(model, batch, entity)
    node = {k: gr.abs().sum(-1) for k, (gr, _x) in g.items()}
    cg = _col_grads(model, batch, entity, names)
    col = {k: gr.abs().sum(dim=(0, 2)) for k, (gr, _x) in cg.items()}
    return Explanation(_cpu(node_to_edge(batch, node, ets)), _cpu(col), time.time() - t0)


def explain_ig(model, batch, entity, ets, names, *, steps: int = 32, **_) -> Explanation:
    t0 = time.time()
    alphas = [(i + 0.5) / steps for i in range(steps)]  # midpoint Riemann sum
    acc_n, acc_c, xs_n, xs_c = {}, {}, {}, {}
    for a in alphas:
        for k, (gr, x) in _node_grads(model, batch, entity, a).items():
            acc_n[k] = acc_n.get(k, 0) + gr / steps
            xs_n[k] = x
        for k, (gr, x) in _col_grads(model, batch, entity, names, a).items():
            acc_c[k] = acc_c.get(k, 0) + gr / steps
            xs_c[k] = x
    node = {k: (xs_n[k] * acc_n[k]).sum(-1).abs() for k in acc_n}
    col = {k: (xs_c[k] * acc_c[k]).sum(dim=(0, 2)).abs() for k in acc_c}
    return Explanation(_cpu(node_to_edge(batch, node, ets)), _cpu(col), time.time() - t0)


@torch.no_grad()
def explain_occlusion(model, batch, entity, ets, names, **_) -> Explanation:
    t0 = time.time()
    p0 = torch.sigmoid(M.logit(model, batch, entity))
    edge = {}
    for et in ets:
        E = batch[et].edge_index.size(1)
        sc = torch.zeros(E, device=p0.device)
        for e in range(E):
            keep = torch.ones(E, dtype=torch.bool, device=p0.device)
            keep[e] = False
            sc[e] = (torch.sigmoid(M.logit(model, M.keep_edges(batch, {et: keep}), entity)) - p0).abs()
        edge[et] = sc
    return Explanation(_cpu(edge), None, time.time() - t0)


@torch.no_grad()
def explain_occlusion_signed(model, batch, entity, ets, names, *, target: int, **_) -> Explanation:
    """Signed occlusion: how much each edge *supports* the target class,
    P(target | G) - P(target | G without e). Positive = evidence for the target, negative =
    evidence against it (the half GraphFramEx-style unsigned masks cannot express)."""
    t0 = time.time()
    p0 = torch.sigmoid(M.logit(model, batch, entity))
    sign = 1.0 if target == 1 else -1.0
    edge = {}
    for et in ets:
        E = batch[et].edge_index.size(1)
        sc = torch.zeros(E, device=p0.device)
        for e in range(E):
            keep = torch.ones(E, dtype=torch.bool, device=p0.device)
            keep[e] = False
            sc[e] = sign * (p0 - torch.sigmoid(M.logit(model, M.keep_edges(batch, {et: keep}), entity)))
        edge[et] = sc
    return Explanation(_cpu(edge), None, time.time() - t0)


COEFFS = {"edge_size": 0.005, "edge_ent": 1.0, "feat_size": 1.0, "feat_ent": 0.1, "EPS": 1e-15}


def explain_gnnexplainer(model, batch, entity, ets, names, *, target: int, epochs: int = 100,
                         lr: float = 0.01, columns: bool = True, seed: int = 0, ent_scope: str = "type",
                         pred_loss: str = "bce", tie_links: bool = False, **_) -> Explanation:
    """ent_scope="type": edge entropy averaged within each edge type (PyG's hetero GNNExplainer).
    ent_scope="global": one mean over all active edges, as GNNExplainer on a homogeneous graph; in
    small edge types the per-type mean lets the entropy pull beat the size penalty, so the random
    init decides kept vs dropped. The size term is a sum, so it is the same
    either way.
    pred_loss="bce": BCE toward the target label (PyG); it rewards masks that push P past the real
    prediction. pred_loss="preserve": BCE toward the model's own probability on the full graph, so
    the optimum is p(masked) = p(full) (sufficiency; = model fid- on probability).
    tie_links: one parameter per foreign-key link, shared by its two directions (f2p and rev_f2p);
    the size term then counts each link once and per-type entropy groups by link type."""
    assert ent_scope in ("type", "global"), ent_scope
    assert pred_loss in ("bce", "preserve"), pred_loss
    t0 = time.time()
    torch.manual_seed(seed)
    dev = batch[entity].seed_time.device
    N = sum(batch[nt].num_nodes for nt in batch.node_types)
    std = torch.nn.init.calculate_gain("relu") * math.sqrt(2.0 / (2 * max(N, 1)))
    if tie_links:
        from relgnn_gap.explain.subgraph import link_index
        lid, n_links = link_index(batch, ets)
        lid = {et: v.to(dev) for et, v in lid.items()}
        canon = {et: (et[2], et[1][4:], et[0]) if et[1].startswith("rev_") else et for et in ets}
        tidx = {c: i for i, c in enumerate(dict.fromkeys(canon.values()))}
        ltype = torch.zeros(n_links, dtype=torch.long, device=dev)
        for et in ets:
            ltype[lid[et]] = tidx[canon[et]]
        lp = torch.nn.Parameter(torch.randn(n_links, device=dev) * std)
        eparams = [lp]

        def edge_logits():
            return {et: lp[lid[et]] for et in ets}
    else:
        ep = {et: torch.nn.Parameter(torch.randn(batch[et].edge_index.size(1), device=dev) * std) for et in ets}
        eparams = list(ep.values())

        def edge_logits():
            return ep
    cp = ({nt: torch.nn.Parameter(torch.randn(len(c), device=dev) * 0.1) for nt, c in names.items()}
          if columns else {})
    opt = torch.optim.Adam(eparams + list(cp.values()), lr=lr)
    if pred_loss == "preserve":
        with torch.no_grad():
            y = torch.sigmoid(M.logit(model, batch, entity)).detach()
    else:
        y = torch.tensor(float(target), device=dev)
    act_e = hard_c = None
    c = COEFFS

    def ent(m):
        return -m * torch.log(m + c["EPS"]) - (1 - m) * torch.log(1 - m + c["EPS"])

    def groups():  # active mask logits, one group per edge type (or link type when tied)
        if tie_links:
            return [lp[act_e & (ltype == t)] for t in range(len(tidx))]
        return [ep[et][act_e[et]] for et in ets]

    for i in range(epochs):
        opt.zero_grad()
        with M.soft_edge_masks(model, edge_logits(), batch, apply_sigmoid=True), \
                M.column_masks(model, cp, apply_sigmoid=True):
            z = M.logit(model, batch, entity)
        loss = F.binary_cross_entropy_with_logits(z, y)
        if i == 0:  # PyG: regularize only entries that can receive gradient
            loss.backward(retain_graph=True)
            act_e = (lp.grad != 0) if tie_links else {et: (p.grad != 0) for et, p in ep.items()}
            hard_c = {nt: (p.grad != 0) for nt, p in cp.items()}
            opt.zero_grad()
        ms = [g.sigmoid() for g in groups() if g.numel()]
        if ms and ent_scope == "type":
            for m in ms:
                loss = loss + c["edge_size"] * m.sum() + c["edge_ent"] * ent(m).mean()
        elif ms:
            m = torch.cat(ms)
            loss = loss + c["edge_size"] * m.sum() + c["edge_ent"] * ent(m).mean()
        for nt, p in cp.items():
            m = p[hard_c[nt]].sigmoid()
            if m.numel():
                loss = loss + c["feat_size"] * m.mean() + c["feat_ent"] * ent(m).mean()
        loss.backward()
        opt.step()
    if tie_links:
        lm = lp.detach().sigmoid() * act_e
        edge = {et: lm[lid[et]] for et in ets}
    else:
        edge = {et: p.detach().sigmoid() * act_e[et] for et, p in ep.items()}
    col = {nt: p.detach().sigmoid() * hard_c[nt] for nt, p in cp.items()} if columns else None
    return Explanation(_cpu(edge), _cpu(col), time.time() - t0,
                       {"final_loss": float(loss.detach()), "final_logit": float(z.detach()),
                        "target": float(y)})


def _gx(**fixed):
    return lambda *a, **k: explain_gnnexplainer(*a, **dict(k, **fixed))


EXPLAINERS = {
    "random": explain_random,
    "distance": explain_distance,
    "saliency": explain_saliency,
    "ig": explain_ig,
    "occlusion": explain_occlusion,
    "occlusion_signed": explain_occlusion_signed,
    "gnnexplainer": explain_gnnexplainer,
    "gnnexplainer_basic": _gx(columns=False),
    "gnnexplainer_global": _gx(ent_scope="global"),
    "gnnexplainer_global_basic": _gx(columns=False, ent_scope="global"),
    "gnnexplainer_pres": _gx(columns=False, pred_loss="preserve"),
    "gnnexplainer_pres_tied": _gx(columns=False, pred_loss="preserve", tie_links=True),
    "gnnexplainer_pres_global": _gx(columns=False, pred_loss="preserve", ent_scope="global"),
}
