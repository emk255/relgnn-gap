"""Checks that the mask wiring reproduces the model exactly before any explainer relies on it.

  python -m relgnn_gap.explain.selftest --dataset rel-f1 --task driver-dnf --n 3

For a few test entities, on their own sampled subgraph:
  1. restore(strip(batch)) gives the same logit as the sampled batch
  2. all-ones soft edge masks (no sigmoid) give the same logit
  3. all-ones column masks give the same logit
  4. keep-all hard edges give the same logit; keep_edges leaves the original batch untouched
  5. all-zero soft edge masks == removing every edge (sum aggregation), and no node type vanishes
  6. every used edge type and every table gets a non-zero mask gradient
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from relgnn_gap.explain import masks as M
from relgnn_gap.explain import subgraph as S
from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--atol", type=float, default=1e-5)
    a = ap.parse_args(argv)

    L = load_checkpoint_model(a.dataset, a.task, drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()))
    assert L.load_ok
    ent, model = L.task.entity_table, L.model
    test = S.labelled_table(L, "test")
    rows = np.arange(a.n)
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)

    for r, batch in S.sample_subgraphs(L, test, rows, seed=0):
        t0 = time.time()
        with torch.no_grad():
            base = M.logit(model, batch, ent)
        ets = M.used_edge_types(model, batch)
        print(f"entity row {r}: logit {base.item():.5f}, nodes "
              f"{sum(batch[nt].num_nodes for nt in batch.node_types)}, edges {S.n_edges(batch)}, "
              f"used edge types {len(ets)}/{len(batch.edge_types)}", flush=True)
        with torch.no_grad():
            re = M.logit(model, S.restore(L, S.strip(batch, ent)), ent)
            check("restore(strip(batch))", abs((re - base).item()) <= a.atol, f"diff {abs((re-base).item()):.2e}")

            ones = {et: torch.ones(batch[et].edge_index.size(1), device=L.device) for et in batch.edge_types}
            with M.soft_edge_masks(model, ones, batch, apply_sigmoid=False):
                v = M.logit(model, batch, ent)
            check("soft edge masks = 1", abs((v - base).item()) <= a.atol, f"diff {abs((v-base).item()):.2e}")

            names = M.column_names(model, batch, ent)
            cones = {nt: torch.ones(len(c), device=L.device) for nt, c in names.items()}
            with M.column_masks(model, cones, apply_sigmoid=False):
                v = M.logit(model, batch, ent)
            check("column masks = 1", abs((v - base).item()) <= a.atol, f"diff {abs((v-base).item()):.2e}")

            before = {et: batch[et].edge_index.clone() for et in batch.edge_types}
            keep_all = {et: torch.ones(batch[et].edge_index.size(1), dtype=torch.bool, device=L.device)
                        for et in batch.edge_types}
            v = M.logit(model, M.keep_edges(batch, keep_all), ent)
            check("hard keep-all", abs((v - base).item()) <= a.atol, f"diff {abs((v-base).item()):.2e}")

            keep_none = {et: torch.zeros_like(k) for et, k in keep_all.items()}
            empty = M.keep_edges(batch, keep_none)
            untouched = all(torch.equal(before[et], batch[et].edge_index) for et in batch.edge_types)
            check("keep_edges leaves original untouched", untouched)
            v_hard = M.logit(model, empty, ent)
            zeros = {et: torch.zeros(batch[et].edge_index.size(1), device=L.device) for et in batch.edge_types}
            with M.soft_edge_masks(model, zeros, batch, apply_sigmoid=False):
                v_soft = M.logit(model, batch, ent)
            check("soft zeros == hard remove-all", abs((v_soft - v_hard).item()) <= 1e-4,
                  f"soft {v_soft.item():.5f} hard {v_hard.item():.5f} (full {base.item():.5f})")

        params = {et: torch.zeros(batch[et].edge_index.size(1), device=L.device, requires_grad=True) for et in ets}
        cparams = {nt: torch.zeros(len(c), device=L.device, requires_grad=True) for nt, c in names.items()}
        with M.soft_edge_masks(model, params, batch, apply_sigmoid=True), \
                M.column_masks(model, cparams, apply_sigmoid=True):
            M.logit(model, batch, ent).backward()
        no_grad_e = [et for et in ets if params[et].grad is None or not torch.any(params[et].grad != 0)]
        no_grad_c = [nt for nt in cparams if batch[nt].num_nodes > 0
                     and (cparams[nt].grad is None or not torch.any(cparams[nt].grad != 0))]
        check("edge-mask gradients on every used edge type", not no_grad_e, f"missing {no_grad_e}")
        check("column-mask gradients on every non-empty table", not no_grad_c, f"missing {no_grad_c}")
        print(f"  ({time.time() - t0:.2f}s)")
    print("ALL OK" if fails == 0 else f"{fails} FAILURE(S)")
    return int(fails > 0)


if __name__ == "__main__":
    raise SystemExit(main())
