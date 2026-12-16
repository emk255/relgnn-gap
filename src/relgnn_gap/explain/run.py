"""Explain RelGNN test predictions and score the explanations (GraphFramEx protocol).

  python -m relgnn_gap.explain.run --dataset rel-f1 --task driver-dnf \
      --explainers random,distance,saliency,ig,occlusion,gnnexplainer,gnnexplainer_basic \
      [--n 500] [--k 1,5,10,20,50,100] [--shard 0 --num-shards 4] [--limit 10]

Outputs under $RESULTS/EXPLAIN/<dataset>__<task>/ (per shard):
  entities_s<i>.csv   row, label, batched / single-subgraph probability, outcome, subgraph size
  fidelity_s<i>.csv   one row per entity x explainer x unit (edge | link) x k x nature (hard | soft);
                      GNNExplainer variants also get unit=kept (links with mask > 0.5, k recorded as 0)
                      with p_full, p_S (explanation only), p_out (explanation removed)
  masks_s<i>.pt       per entity: stripped subgraph, column names, every explainer's scores
  run_s<i>.json       threshold tau (F1-optimal on outer val), config, timings
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from relgnn_gap.explain import context as C
from relgnn_gap.explain import masks as M
from relgnn_gap.explain import subgraph as S
from relgnn_gap.explain.subgraph import link_index  # noqa: F401  (re-exported)
from relgnn_gap.explain.explainers import EXPLAINERS
from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model
from relgnn_gap.explain.metrics import per_entity_fidelity, summarize


def _flatten(scores: dict[tuple, torch.Tensor], ets):
    return torch.cat([scores[et].float().view(-1) for et in ets]) if ets else torch.zeros(0)


def _unflatten(flat: torch.Tensor, batch, ets):
    out, i = {}, 0
    for et in ets:
        n = batch[et].edge_index.size(1)
        out[et] = flat[i:i + n]
        i += n
    return out


def transform(scores, batch, ets, unit: str, k: int, links):
    """Top-k selection over directed edges or FK links. Returns (keep bool flat, soft weights flat)."""
    flat = _flatten(scores, ets)
    if flat.numel() == 0:
        return flat.bool(), flat
    rng = (flat.max() - flat.min()).clamp_min(1e-12)
    norm = (flat - flat.min()) / rng  # GraphFramEx `clean`: min-max normalization
    if unit == "kept":  # GNNExplainer's own choice: every FK link whose mask is above 0.5 (k ignored)
        lid, n_links = links
        lid_flat = _flatten(lid, ets).long()
        lscore = torch.full((n_links,), -float("inf")).scatter_reduce(0, lid_flat, flat, "amax")
        lnorm = torch.zeros(n_links).scatter_reduce(0, lid_flat, norm, "amax", include_self=False)
        keep = (lscore > 0.5)[lid_flat]
        w = torch.where(keep, lnorm[lid_flat], torch.zeros_like(norm))
        return keep, w
    if unit == "edge":
        order = torch.argsort(flat, descending=True, stable=True)
        keep = torch.zeros_like(flat, dtype=torch.bool)
        keep[order[:k]] = True
        w = torch.where(keep, norm, torch.zeros_like(norm))
    else:
        lid, n_links = links
        lid_flat = _flatten(lid, ets).long()
        lscore = torch.full((n_links,), -float("inf")).scatter_reduce(0, lid_flat, flat, "amax")
        lnorm = torch.zeros(n_links).scatter_reduce(0, lid_flat, norm, "amax", include_self=False)
        order = torch.argsort(lscore, descending=True, stable=True)
        lkeep = torch.zeros(n_links, dtype=torch.bool)
        lkeep[order[:k]] = True
        keep = lkeep[lid_flat]
        w = torch.where(keep, lnorm[lid_flat], torch.zeros_like(norm))
    return keep, w


@torch.no_grad()
def evaluate(model, batch, entity, ets, keep, w, nature: str):
    """(p_S, p_out): probability with only the explanation, and with the explanation removed."""
    dev = batch[entity].seed_time.device
    keep, w = keep.to(dev), w.to(dev)
    if nature == "hard":
        kS = _unflatten(keep, batch, ets)
        kO = _unflatten(~keep, batch, ets)
        # unused edge types (no module consumes them) are left as they are
        pS = torch.sigmoid(M.logit(model, M.keep_edges(batch, kS), entity))
        pO = torch.sigmoid(M.logit(model, M.keep_edges(batch, kO), entity))
    else:
        with M.soft_edge_masks(model, _unflatten(w, batch, ets), batch, apply_sigmoid=False):
            pS = torch.sigmoid(M.logit(model, batch, entity))
        with M.soft_edge_masks(model, _unflatten(1 - w, batch, ets), batch, apply_sigmoid=False):
            pO = torch.sigmoid(M.logit(model, batch, entity))
    return float(pS), float(pO)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--explainers", default="random,distance,saliency,ig,occlusion,gnnexplainer,gnnexplainer_basic")
    ap.add_argument("--n", type=int, default=None, help="entities, stratified TP/FP/TN/FN (default: all)")
    ap.add_argument("--k", default="1,5,10,20,50,100")
    ap.add_argument("--units", default="edge,link")
    ap.add_argument("--natures", default="hard,soft")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--gnnexp-lr", type=float, default=0.01, help="GNNExplainer Adam lr (PyG default 0.01)")
    ap.add_argument("--focus", default="model", choices=["model", "phenomenon"],
                    help="GNNExplainer target: predicted label (model) or true label (phenomenon)")
    ap.add_argument("--gnnexp-seeds", default="", help="extra GNNExplainer init seeds (masks only, for stability)")
    ap.add_argument("--threshold", default="f1", choices=["f1", "balanced"],
                    help="how tau is chosen on outer-val: F1-optimal or balanced accuracy (Youden's J)")
    ap.add_argument("--occlusion-max-edges", type=int, default=5000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many entities (smoke runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out_root) / "EXPLAIN" / (f"{a.dataset}__{a.task}" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_s{a.shard}"
    if (out / f"fidelity{sfx}.csv").exists() and not a.force:
        print(f"skip: {out}/fidelity{sfx}.csv exists")
        return 0

    t_start = time.time()
    L = load_checkpoint_model(a.dataset, a.task, drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()))
    assert L.load_ok, L.info
    ent, model = L.task.entity_table, L.model
    names_x = [e for e in a.explainers.split(",") if e]
    ks = [int(k) for k in a.k.split(",")]
    units, natures = a.units.split(","), a.natures.split(",")
    extra_seeds = [int(s) for s in a.gnnexp_seeds.split(",") if s]

    val, test = S.labelled_table(L, "val"), S.labelled_table(L, "test")
    tgt = L.task.target_col
    p_val = S.predict(L, val)
    tau = S.threshold(val.df[tgt].to_numpy(), p_val, a.threshold)
    p_test = S.predict(L, test)
    y_test = test.df[tgt].to_numpy().astype(int)
    rows = S.select_rows(y_test, p_test, tau, a.n, seed=a.seed)
    rows = rows[a.shard::a.num_shards]
    if a.limit:
        rows = rows[: a.limit]
    print(f"[explain] tau={tau:.4f} ({a.threshold} on val), explaining {len(rows)} entities "
          f"(shard {a.shard}/{a.num_shards}), explainers {names_x}", flush=True)

    ent_rows, fid_rows, store = [], [], []
    for i, (r, batch) in enumerate(S.sample_subgraphs(L, test, rows, seed=a.seed + 1000 * a.shard)):
        t0 = time.time()
        with torch.no_grad():
            p_full = float(torch.sigmoid(M.logit(model, batch, ent)))
        ets = M.used_edge_types(model, batch, ent)
        n_e = sum(batch[et].edge_index.size(1) for et in ets)
        y = int(y_test[r])
        yhat = int(p_full >= tau)
        erow = {"row": r, "y": y, "p_batched": float(p_test[r]), "p_full": p_full, "yhat": yhat,
                "outcome": S.outcome(np.array([y]), np.array([yhat]))[0],
                "n_nodes": int(sum(batch[nt].num_nodes for nt in batch.node_types)),
                "n_edges_used": n_e, "n_edge_types_used": len(ets)}
        # does the entity's history support or oppose its prediction? (see explain/context.py)
        erow["p_nolinks"] = C.no_links_prob(model, batch, ent)
        erow["context_effect"] = C.effect(p_full, erow["p_nolinks"], yhat)
        erow["context"] = C.label(erow["context_effect"], n_e)
        ent_rows.append(erow)
        if n_e == 0:
            print(f"  [{i}] row {r}: no edges, skipped", flush=True)
            continue
        names = M.column_names(model, batch, ent)
        links = link_index(batch, ets)
        erow["n_links"] = links[1]
        target = yhat if a.focus == "model" else y
        rec = {"row": r, "meta": S.strip(batch, ent), "col_names": names, "ets": ets, "expl": {}}
        for name in names_x:
            if name.startswith("occlusion") and n_e > a.occlusion_max_edges:
                continue
            ex = EXPLAINERS[name](model, batch, ent, ets, names, target=target, epochs=a.epochs, seed=a.seed,
                                   lr=a.gnnexp_lr)
            rec["expl"][name] = {"edge": ex.edge, "col": ex.col, "seconds": ex.seconds, "info": ex.info}
            for unit in units + (["kept"] if name.startswith("gnnexplainer") else []):
                for k in ([0] if unit == "kept" else ks):
                    keep, w = transform(ex.edge, batch, ets, unit, k, links)
                    for nature in natures:
                        pS, pO = evaluate(model, batch, ent, ets, keep, w, nature)
                        fid_rows.append({"row": r, "explainer": name, "unit": unit, "k": k, "nature": nature,
                                         "n_kept_edges": int(keep.sum()), "p_full": p_full, "p_S": pS,
                                         "p_out": pO, "y": y, "outcome": erow["outcome"],
                                         "seconds": ex.seconds})
        for gname in [n for n in names_x if n.startswith("gnnexplainer") and not n.endswith("_basic")]:
            for s in extra_seeds:
                ex = EXPLAINERS[gname](model, batch, ent, ets, names, target=target, epochs=a.epochs, seed=s,
                                       lr=a.gnnexp_lr)
                rec["expl"][f"{gname}@seed{s}"] = {"edge": ex.edge, "col": ex.col, "seconds": ex.seconds}
        store.append(rec)
        print(f"  [{i}] row {r} {erow['outcome']} p={p_full:.3f} edges={n_e} links={links[1]} "
              f"({time.time() - t0:.1f}s)", flush=True)

    pd.DataFrame(ent_rows).to_csv(out / f"entities{sfx}.csv", index=False)
    fid = pd.DataFrame(fid_rows)
    torch.save(store, out / f"masks{sfx}.pt")
    (out / f"run{sfx}.json").write_text(json.dumps({
        "tau": tau, "args": vars(a), "n_entities": len(rows), "seconds": time.time() - t_start,
        "load_info": L.info}, indent=2, default=str))
    if len(fid):
        f = pd.concat([fid.reset_index(drop=True),
                       per_entity_fidelity(fid.p_full, fid.p_S, fid.p_out, fid.y, tau)], axis=1)
        f.to_csv(out / f"fidelity{sfx}.csv", index=False)
        sm = summarize(f[(f.unit == "edge") & (f.nature == "hard")], ["explainer", "k"])
        cols = ["explainer", "k", "n", "model_fid+_prob", "model_fid-_prob", "model_charact_prob",
                "model_charact_acc", "phen_charact_acc"]
        print(sm[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        (out / f"fidelity{sfx}.csv").write_text("")
    print(f"[explain] wrote {out} in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
