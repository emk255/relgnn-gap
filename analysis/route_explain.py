"""Route-instance explainers vs typed-edge ones, on the oracle rows (src/relgnn_gap/explain/routes.py).

  python analysis/route_explain.py --dataset rel-f1 --task driver-dnf \
      --dir $RESULTS/EXPLAIN/rel-f1__driver-dnf_gent --rows-from $RESULTS/EXPLAIN/rel-f1__driver-dnf_gent_oracle \
      --shard 0 --num-shards 10

Same frozen model, rows, timestamps and subgraphs as the typed-edge runs: subgraphs are restored
from --dir's masks_s*.pt; rows are those of --rows-from (oracle_s*.csv), or every row in --dir.
Each explainer scores route instances; each explanation is scored, hard deletion only, as
  unit=route       keep only / remove the top-k instances inside their routes (route_keep);
  unit=route_proj  the FK links those k instances cover, kept alone / removed on the input graph
                   (keep_edges): the route explanation read as an ordinary subgraph;
  unit=route_link  top-k FK links ranked by the best instance using them (a link explainer
                   built from route scores; matched k against the typed-edge link explainers).
Coverage per line: n_inst (instances selected), n_links_cov / n_edges_cov (distinct FK links /
directed edges those instances own), n_kept_edges (edges kept on the input graph, link units).
Per row and unit spec (gate both | attn, tied | per layer), checks_s<i>.csv: keep-all = p_full,
remove-all = p with no links, all-ones soft dials = p_full, dim-dim route deletion = input-edge
deletion, per-layer units with the same keep in every layer = tied units, pre-hook calls =
layers x routes.
Writes into --out (default <dir>_route): fidelity_s<i>.csv, checks_s<i>.csv, masks_s<i>.pt.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.explain import masks as M  # noqa: E402
from relgnn_gap.explain import routes as R  # noqa: E402
from relgnn_gap.explain import subgraph as S  # noqa: E402
from relgnn_gap.explain.metrics import per_entity_fidelity  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dir", required=True, help="typed-edge run dir whose subgraphs are reused")
    ap.add_argument("--rows-from", default=None, help="oracle dir; its rows are explained")
    ap.add_argument("--out", default=None)
    ap.add_argument("--explainers", default=",".join(R.EXPLAINERS))
    ap.add_argument("--k", default="1,5,10,20")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--focus", default="model", choices=["model", "phenomenon"])
    ap.add_argument("--occlusion-max-inst", type=int, default=5000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atol", type=float, default=1e-5)
    a = ap.parse_args(argv)

    from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model

    d = Path(a.dir)
    out = Path(a.out) if a.out else d.parent / f"{d.name}_route"
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_s{a.shard}"
    if (out / f"fidelity{sfx}.csv").exists():
        print(f"skip: {out}/fidelity{sfx}.csv exists")
        return 0
    t_start = time.time()
    L = load_checkpoint_model(a.dataset, a.task, drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()),
                              verbose=False)
    model, ent = L.model, L.task.entity_table
    model.eval()
    tau = json.loads(sorted(d.glob("run_s*.json"))[0].read_text())["tau"]
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))]).drop_duplicates("row").set_index("row")
    recs = {}
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            recs.setdefault(rec["row"], {"meta": rec["meta"], "ets": rec["ets"]})
    if a.rows_from:
        rows = sorted(pd.concat([pd.read_csv(f, usecols=["row"]) for f in
                                 sorted(Path(a.rows_from).glob("oracle_s*.csv"))]).row.unique().tolist())
    else:
        rows = sorted(recs)
    rows = [r for r in rows if r in recs][a.shard::a.num_shards]
    if a.limit:
        rows = rows[: a.limit]
    names_x = [e for e in a.explainers.split(",") if e]
    ks = [int(k) for k in a.k.split(",")]
    print(f"[route] {d.name}: shard {a.shard}/{a.num_shards}: {len(rows)} rows, explainers {names_x}", flush=True)

    fid_rows, checks, store = [], [], []
    for i, r in enumerate(rows):
        t0 = time.time()
        batch, ets = S.restore(L, recs[r]["meta"]), recs[r]["ets"]
        dev = batch[ent].seed_time.device
        lid, n_links = S.link_index(batch, ets)
        lid = {et: v.to(dev) for et, v in lid.items()}
        e = ents.loc[r]
        y = int(e.y)
        target = int(e.yhat) if a.focus == "model" else y

        @torch.no_grad()
        def p_links(inL):  # keep the FK links in inL (bool [n_links]) on the input graph
            keep = {et: inL[lid[et]] for et in ets}
            return float(torch.sigmoid(M.logit(model, M.keep_edges(batch, keep), ent)))

        @torch.no_grad()
        def p_inst(RI, keep, counter=None):
            with R.route_keep(model, RI, keep, counter):
                return float(torch.sigmoid(M.logit(model, batch, ent)))

        with torch.no_grad():
            p_full = float(torch.sigmoid(M.logit(model, batch, ent)))
        p_empty = p_links(torch.zeros(n_links, dtype=torch.bool, device=dev))
        RIs, msg = {}, []
        for spec in dict.fromkeys(R.EXPLAINERS[n][1] for n in names_x):
            RI = RIs[spec] = R.route_instances(model, batch, ets, gate=spec[0], per_layer=spec[1])
            with torch.no_grad(), R.route_soft_masks(model, RI, torch.ones(RI.n, device=dev), apply_sigmoid=False):
                p_soft1 = float(torch.sigmoid(M.logit(model, batch, ent)))
            ones = torch.ones(RI.n, dtype=torch.bool, device=dev)
            calls: list = []
            p_keepall = p_inst(RI, ones, calls)
            p_none = p_inst(RI, ~ones)
            # dim-dim routes: deleting units there must equal deleting the same input edges
            g = torch.Generator(device="cpu").manual_seed(r)
            coin = (torch.rand(RI.n_base, generator=g) < 0.5).to(dev)
            coin = coin.repeat(RI.n // RI.n_base) if RI.n_base else coin
            dd = torch.zeros(RI.n, dtype=torch.bool, device=dev)
            for rt in RI.routes:
                if rt[0] == "dim-dim":
                    for li in (range(RI.n_layers) if RI.per_layer else [0]):
                        dd[RI.ids(rt, "edge", li)] = True
            dd_diff = np.nan
            if dd.any():
                drop = dd & coin
                cov = R.covered_edges(RI, drop, batch, ets)
                with torch.no_grad():
                    p_e = float(torch.sigmoid(M.logit(model, M.keep_edges(batch, {et: ~m for et, m in cov.items()}),
                                                      ent)))
                dd_diff = abs(p_inst(RI, ~drop) - p_e)
            tied_diff = np.nan
            if RI.per_layer:  # the same keep in every layer = the tied unit
                RIt = R.route_instances(model, batch, ets, gate=spec[0], per_layer=False)
                tied_diff = abs(p_inst(RI, coin) - p_inst(RIt, coin[: RI.n_base]))
            ck = {"row": r, "gate": spec[0], "per_layer": spec[1], "n_inst": RI.n, "n_routes": len(RI.routes),
                  "n_links": n_links, "n_edges": int(sum(batch[et].edge_index.size(1) for et in ets)),
                  "p_full": p_full, "p_full_stored": float(e.p_full), "p_empty": p_empty,
                  "d_keepall": abs(p_keepall - p_full), "d_soft_ones": abs(p_soft1 - p_full),
                  "d_removeall": abs(p_none - p_empty), "d_dimdim": dd_diff, "d_tied": tied_diff,
                  "hook_calls": len(calls), "hook_expected": RI.n_layers * len(RI.routes)}
            checks.append(ck)
            bad = [x for x in ("d_keepall", "d_soft_ones", "d_removeall", "d_dimdim", "d_tied") if ck[x] > a.atol]
            if bad or ck["hook_calls"] != ck["hook_expected"]:
                print(f"  [{i}] row {r} CHECK FAILED {spec} {bad} {ck}", flush=True)
            msg.append(f"{spec[0]}{'/layer' if spec[1] else ''}: n={RI.n} max check "
                       f"{np.nanmax([ck[x] for x in ('d_keepall', 'd_soft_ones', 'd_removeall', 'd_dimdim', 'd_tied')]):.1e} "
                       f"hooks {ck['hook_calls']}/{ck['hook_expected']}")

        rec = {"row": r, "units": {spec: {"n": RI.n, "n_base": RI.n_base, "routes": RI.routes,
                                          "route_of": RI.route_of.cpu(), "node_of": RI.node_of.cpu()}
                                   for spec, RI in RIs.items()}, "expl": {}}
        for name in names_x:
            fn, spec = R.EXPLAINERS[name]
            RI = RIs[spec]
            if name.startswith("occlusion") and RI.n > a.occlusion_max_inst:
                continue
            ex = fn(model, batch, ent, RI, target=target, epochs=a.epochs, lr=a.lr, seed=a.seed)
            sc = ex.edge["route"].to(dev)
            rec["expl"][name] = {"route": ex.edge["route"], "spec": spec, "seconds": ex.seconds, "info": ex.info}
            order = torch.argsort(sc, descending=True, stable=True)
            lsc = R.link_scores(RI, sc, lid, n_links)
            lorder = torch.argsort(lsc, descending=True, stable=True)
            for k in ks:
                sel = torch.zeros(RI.n, dtype=torch.bool, device=dev)
                sel[order[:k]] = True
                cov = R.covered_edges(RI, sel, batch, ets)
                inL = R.links_of(cov, lid, n_links)
                base = {"row": r, "explainer": name, "gate": spec[0], "per_layer": spec[1], "k": k,
                        "nature": "hard", "p_full": p_full, "y": y, "outcome": e.outcome, "seconds": ex.seconds,
                        "n_inst": int(sel.sum()), "n_links_cov": int(inL.sum()),
                        "n_edges_cov": int(sum(int(m.sum()) for m in cov.values()))}
                fid_rows.append({**base, "unit": "route", "p_S": p_inst(RI, sel), "p_out": p_inst(RI, ~sel),
                                 "n_kept_edges": base["n_edges_cov"]})
                fid_rows.append({**base, "unit": "route_proj", "p_S": p_links(inL), "p_out": p_links(~inL),
                                 "n_kept_edges": int(sum(int(inL[lid[et]].sum()) for et in ets))})
                lk = torch.zeros(n_links, dtype=torch.bool, device=dev)
                lk[lorder[:k]] = True
                fid_rows.append({**base, "unit": "route_link", "p_S": p_links(lk), "p_out": p_links(~lk),
                                 "n_inst": np.nan, "n_links_cov": int(lk.sum()), "n_edges_cov": np.nan,
                                 "n_kept_edges": int(sum(int(lk[lid[et]].sum()) for et in ets))})
        store.append(rec)
        print(f"  [{i}] row {r} {e.outcome} p={p_full:.4f} links={n_links} | " + " | ".join(msg)
              + f" ({time.time() - t0:.1f}s)", flush=True)

    fid = pd.DataFrame(fid_rows)
    if len(fid):
        fid = pd.concat([fid.reset_index(drop=True),
                         per_entity_fidelity(fid.p_full, fid.p_S, fid.p_out, fid.y, tau)], axis=1)
    fid.to_csv(out / f"fidelity{sfx}.csv", index=False)
    pd.DataFrame(checks).to_csv(out / f"checks{sfx}.csv", index=False)
    torch.save(store, out / f"masks{sfx}.pt")
    print(f"[route] wrote {out} in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
