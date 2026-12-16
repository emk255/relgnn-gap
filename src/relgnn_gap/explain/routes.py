"""Route-instance units: explain RelGNN with one unit per (atomic route, fact row) instead of per edge.

The typed-edge explainers put one dial on each directed edge, shared by every RelGNN module that
reads that edge type (all routes, all layers; masks.edge_type_modules). A route instance is finer:

  dim-fact-dim route  dim_v -> fact -> dim_q   (one module, its own weights)
      instance = (route, fact row f): f's attention edge (f, f2p_q, dim_q) and f's aggregation
      edge (dim_v, rev_f2p_v, f) *inside that route only*. A results row with 3 FKs is in 6
      routes, so it has 6 instances; the same database edge is shared by several of them.
  dim-dim route  (one FK table): instance = one directed edge. Each such edge type is read by
      exactly one route, so here route instances and directed edges coincide.

Deleting an instance cannot be done on the input graph (keep_edges would remove the edge from
every route). `route_keep` filters the edge lists each route module receives, through a forward
pre-hook on that module, in every layer. The filtering happens before the module runs, so
RelGNN's simplified_MP rules behave as on a real graph with those edges missing (a route with no
attention edges is skipped; one with no aggregation edges uses the fact state untransformed).

By default instances are tied across layers (one dial / one keep bit used by the module of that
route in every layer). Edge types outside `ets` (cannot reach the seed) are left untouched.

Two options (route_instances): gate="attn" owns only the attention edge (the gate multiplies
Eq. 5's attention-weighted message; aggregation / FUSE edges are never touched), and per_layer
gives each layer its own unit.

Explainers (scores per unit; EXPLAINERS below, each with its unit spec):
  random_route, occlusion_route (|p - p(without instance)|, one forward each),
  gnnexplainer_route (BCE to the target label), gnnexplainer_route_pres (BCE to p_full),
  gnnexplainer_route_pres_global (the same, entropy averaged over all instances, not per route);
  *_attn: gate="attn"; gnnexplainer_route_pres_attn_layer: gate="attn", per_layer.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from relgnn_gap.explain import masks as M
from relgnn_gap.explain.explainers import COEFFS, Explanation


@dataclass
class RouteInstances:
    n: int                                     # number of units (= n_base, or n_base x layers if per_layer)
    n_base: int                                # instances per layer
    route_of: torch.Tensor                     # [n] route index into `routes`
    group_of: torch.Tensor                     # [n] entropy group: route, or (layer, route) if per_layer
    node_of: torch.Tensor                      # [n_base] fact node (dim-fact-dim) or edge index (dim-dim)
    routes: list[tuple]                        # route keys with >= 1 instance
    # route -> {"attn"|"edge": (et, base id per edge), "aggr": (et, base id per edge)}
    roles: dict[tuple, dict[str, tuple[tuple, torch.Tensor]]] = field(default_factory=dict)
    n_layers: int = 0
    gate: str = "both"                         # "both": attention + aggregation edges; "attn": attention only
    per_layer: bool = False

    def ids(self, route, role, layer: int) -> torch.Tensor:
        base = self.roles[route][role][1]
        return torch.where(base >= 0, base + layer * self.n_base, base) if self.per_layer else base

    def edge_members(self):
        """Yield (route, role, et, unit ids [E_et]) for every edge list a unit owns (every layer), and
        for gate="attn" the src links it references (role aggr_ref; id -1 = no unit)."""
        for r in self.routes:
            for role, (et, _) in self.roles[r].items():
                for li in (range(self.n_layers) if self.per_layer else [0]):
                    yield r, role, et, self.ids(r, role, li)

    def base_of(self, u: int) -> int:
        return u % self.n_base if self.per_layer else u

    def layer_of(self, u: int) -> int | None:
        return u // self.n_base if self.per_layer else None


def route_modules(model):
    """[(layer index, route key, RelGNNConv)] for every layer."""
    return [(li, tuple(route), conv) for li, layer in enumerate(model.gnn.convs)
            for route, conv in layer.convs.items()]


def route_instances(model, batch, ets, *, gate: str = "both", per_layer: bool = False) -> RouteInstances:
    """gate="both": a dim-fact-dim instance owns its fact row's attention and aggregation edges in
    that route. gate="attn": only the attention edge (Eq. 5's attention-weighted message); the
    aggregation (FUSE) edges, and so the fact row's own updated state, are never touched.
    per_layer: a separate unit for each layer (the same edges, the module of one layer only)."""
    assert gate in ("both", "attn"), gate
    ets = set(ets)
    dev = next(model.parameters()).device
    layers = list(model.gnn.convs)
    keys = [tuple(r) for r in layers[0].convs.keys()]
    for layer in layers[1:]:
        assert [tuple(r) for r in layer.convs.keys()] == keys, "layers have different routes"
    off, route_of, node_of, routes, roles = 0, [], [], [], {}

    def E(et):
        return batch[et].edge_index.to(dev) if et in ets else None

    for route in keys:
        if route[0] == "dim-dim":
            et = tuple(route[1:4])
            ei = E(et)
            if ei is None or ei.size(1) == 0:
                continue
            n = ei.size(1)
            roles[route] = {"edge": (et, torch.arange(off, off + n, device=dev))}
            node_of.append(torch.arange(n, device=dev))
        else:
            a_et, g_et = tuple(route[1:4]), tuple(route[4:7])
            ea, eg = E(a_et), E(g_et)
            eg_all = eg
            if gate == "attn":
                eg = None
            fact_nodes = [x for x in (ea[0] if ea is not None else None,     # attention: fact -> dim_q
                                      eg[1] if eg is not None else None)     # aggregation: dim_v -> fact
                          if x is not None and x.numel()]
            if not fact_nodes:
                continue
            uniq = torch.unique(torch.cat(fact_nodes))
            look = torch.full((batch[a_et[0]].num_nodes,), -1, dtype=torch.long, device=dev)
            look[uniq] = torch.arange(off, off + uniq.numel(), device=dev)
            roles[route] = {}
            if ea is not None and ea.size(1):
                roles[route]["attn"] = (a_et, look[ea[0]])
            if eg is not None and eg.size(1):
                roles[route]["aggr"] = (g_et, look[eg[1]])
            elif gate == "attn" and eg_all is not None and eg_all.size(1):
                # the hyperedge's src link: not gated or deleted, but part of what the unit is in the
                # database (coverage, input-graph projection); -1 = fact row without a unit here
                roles[route]["aggr_ref"] = (g_et, look[eg_all[1]])
            n = uniq.numel()
            node_of.append(uniq)
        routes.append(route)
        route_of.append(torch.full((n,), len(routes) - 1, dtype=torch.long, device=dev))
        off += n
    z = torch.zeros(0, dtype=torch.long, device=dev)
    ro = torch.cat(route_of) if route_of else z
    nl = len(layers)
    if per_layer:
        go = torch.cat([ro + li * len(routes) for li in range(nl)])
        ro = ro.repeat(nl)
    else:
        go = ro
    return RouteInstances(off * (nl if per_layer else 1), off, ro, go, torch.cat(node_of) if node_of else z,
                          routes, roles, nl, gate, per_layer)


@contextlib.contextmanager
def route_keep(model, RI: RouteInstances, keep: torch.Tensor, counter: list | None = None):
    """Inside the context every route module sees only the edges of kept units (keep: bool [n]);
    edge lists no unit owns (aggregation edges when gate="attn") are left whole."""
    keep = keep.to(RI.route_of.device).bool()
    assert keep.numel() == RI.n, (keep.numel(), RI.n)
    handles = []

    def make(route, li):
        rl = RI.roles[route]

        def hook(_mod, args):
            x, ei = args[0], args[1]
            if counter is not None:
                counter.append((li, route))
            if route[0] == "dim-dim":
                ids = RI.ids(route, "edge", li)
                assert ei.size(1) == ids.numel(), (route, ei.shape, ids.shape)
                return (x, ei[:, keep[ids]], *args[2:])
            ea, eg = ei
            if "attn" in rl:
                ids = RI.ids(route, "attn", li)
                assert ea.size(1) == ids.numel()
                ea = ea[:, keep[ids]]
            if "aggr" in rl:
                ids = RI.ids(route, "aggr", li)
                assert eg.size(1) == ids.numel()
                eg = eg[:, keep[ids]]
            return (x, (ea, eg), *args[2:])
        return hook

    try:
        for li, route, conv in route_modules(model):
            if route in RI.roles:
                handles.append(conv.register_forward_pre_hook(make(route, li)))
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def route_soft_masks(model, RI: RouteInstances, w: torch.Tensor, *, apply_sigmoid: bool):
    """Multiply each message by its unit's dial w[unit] (or sigmoid of it), inside that route's
    module only: attention messages in the RelGNNConv (after the softmax, so the attention-weighted
    term of Eq. 5; the destination's own term is untouched), aggregation messages in its aggr_conv
    (gate="both" only). Modules and edge lists without units are not masked."""
    assert w.numel() == RI.n
    w = w.view(-1)
    try:
        M._clear(model)
        for li, route, conv in route_modules(model):
            rl = RI.roles.get(route)
            if rl is None:
                continue
            for role, mp in (("edge", conv), ("attn", conv), ("aggr", getattr(conv, "aggr_conv", None))):
                if role not in rl or mp is None:
                    continue
                ids = RI.ids(route, role, li)
                mp.explain = True
                mp._edge_mask = w[ids]
                mp._loop_mask = torch.ones(ids.numel(), dtype=torch.bool, device=ids.device)
                mp._apply_sigmoid = apply_sigmoid
        yield
    finally:
        M._clear(model)


# ---------------------------------------------------------------- coverage and projections

def covered_edges(RI: RouteInstances, sel: torch.Tensor, batch, ets) -> dict[tuple, torch.Tensor]:
    """Directed edges (per edge type in ets) of at least one selected unit (owned, or its src link
    when gate="attn")."""
    out = {et: torch.zeros(batch[et].edge_index.size(1), dtype=torch.bool, device=sel.device) for et in ets}
    for _r, _role, et, ids in RI.edge_members():
        v = ids >= 0
        out[et][v] |= sel[ids[v]]
    return out


def link_scores(RI: RouteInstances, scores: torch.Tensor, lid: dict, n_links: int) -> torch.Tensor:
    """FK link score = max score of the instances that use one of its two directed edges."""
    dev = scores.device
    out = torch.full((n_links,), -float("inf"), device=dev)
    for _r, _role, et, ids in RI.edge_members():
        v = ids >= 0
        out = out.scatter_reduce(0, lid[et].to(dev)[v], scores[ids[v]], "amax")
    return out


def links_of(cov: dict[tuple, torch.Tensor], lid: dict, n_links: int) -> torch.Tensor:
    dev = next(iter(cov.values())).device if cov else "cpu"
    inL = torch.zeros(n_links, dtype=torch.bool, device=dev)
    for et, m in cov.items():
        inL[lid[et].to(dev)[m]] = True
    return inL


# ---------------------------------------------------------------- explainers

def _prob(model, batch, ent):
    return torch.sigmoid(M.logit(model, batch, ent))


def explain_random_route(model, batch, entity, RI, *, seed: int = 0, **_) -> Explanation:
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    return Explanation({"route": torch.rand(RI.n, generator=g)}, None, time.time() - t0)


@torch.no_grad()
def explain_occlusion_route(model, batch, entity, RI, **_) -> Explanation:
    t0 = time.time()
    p0 = _prob(model, batch, entity)
    sc = torch.zeros(RI.n)
    keep = torch.ones(RI.n, dtype=torch.bool, device=RI.route_of.device)
    for i in range(RI.n):
        keep[i] = False
        with route_keep(model, RI, keep):
            sc[i] = float((_prob(model, batch, entity) - p0).abs())
        keep[i] = True
    return Explanation({"route": sc}, None, time.time() - t0)


def explain_gnnexplainer_route(model, batch, entity, RI, *, target: int, epochs: int = 100, lr: float = 0.01,
                               seed: int = 0, ent_scope: str = "type", pred_loss: str = "bce",
                               **_) -> Explanation:
    """explain_gnnexplainer (edges only) with one parameter per route instance. ent_scope="type":
    entropy averaged within each route (per layer too when per_layer; the analogue of PyG's
    per-edge-type mean)."""
    assert ent_scope in ("type", "global") and pred_loss in ("bce", "preserve")
    t0 = time.time()
    torch.manual_seed(seed)
    dev = batch[entity].seed_time.device
    N = sum(batch[nt].num_nodes for nt in batch.node_types)
    std = torch.nn.init.calculate_gain("relu") * math.sqrt(2.0 / (2 * max(N, 1)))
    p = torch.nn.Parameter(torch.randn(RI.n, device=dev) * std)
    opt = torch.optim.Adam([p], lr=lr)
    if pred_loss == "preserve":
        with torch.no_grad():
            y = _prob(model, batch, entity).detach()
    else:
        y = torch.tensor(float(target), device=dev)
    c = COEFFS
    act = None

    def ent(m):
        return -m * torch.log(m + c["EPS"]) - (1 - m) * torch.log(1 - m + c["EPS"])

    for i in range(epochs):
        opt.zero_grad()
        with route_soft_masks(model, RI, p, apply_sigmoid=True):
            z = M.logit(model, batch, entity)
        loss = F.binary_cross_entropy_with_logits(z, y)
        if i == 0:  # regularize only instances that receive gradient (as PyG / explain_gnnexplainer)
            loss.backward(retain_graph=True)
            act = (p.grad != 0) if p.grad is not None else torch.zeros_like(p, dtype=torch.bool)
            opt.zero_grad()
        if ent_scope == "type":
            for gi in torch.unique(RI.group_of).tolist():
                m = p[act & (RI.group_of == gi)].sigmoid()
                if m.numel():
                    loss = loss + c["edge_size"] * m.sum() + c["edge_ent"] * ent(m).mean()
        else:
            m = p[act].sigmoid()
            if m.numel():
                loss = loss + c["edge_size"] * m.sum() + c["edge_ent"] * ent(m).mean()
        loss.backward()
        opt.step()
    sc = p.detach().sigmoid() * act
    return Explanation({"route": sc.float().cpu()}, None, time.time() - t0,
                       {"final_loss": float(loss.detach()), "final_logit": float(z.detach()), "target": float(y),
                        "n_active": int(act.sum())})


def _gr(**fixed):
    return lambda *a, **k: explain_gnnexplainer_route(*a, **dict(k, **fixed))


# name -> (explainer, unit spec for route_instances)
BOTH, ATTN, ATTN_LAYER = (("both", False), ("attn", False), ("attn", True))
EXPLAINERS = {
    "random_route": (explain_random_route, BOTH),
    "occlusion_route": (explain_occlusion_route, BOTH),
    "gnnexplainer_route": (explain_gnnexplainer_route, BOTH),
    "gnnexplainer_route_pres": (_gr(pred_loss="preserve"), BOTH),
    "gnnexplainer_route_pres_global": (_gr(pred_loss="preserve", ent_scope="global"), BOTH),
    # the paper's hyperedges: Eq. 5 attention messages only (FUSE untouched), tied across layers / per layer
    "random_route_attn": (explain_random_route, ATTN),
    "occlusion_route_attn": (explain_occlusion_route, ATTN),
    "gnnexplainer_route_pres_attn": (_gr(pred_loss="preserve"), ATTN),
    "gnnexplainer_route_pres_attn_layer": (_gr(pred_loss="preserve"), ATTN_LAYER),
}
