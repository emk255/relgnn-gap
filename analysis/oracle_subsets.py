"""Best achievable sufficiency of a link set: what any link explainer could reach on a row.

  python analysis/oracle_subsets.py --dataset rel-stack --task user-engagement \
      --dir $RESULTS/EXPLAIN/rel-stack__user-engagement_bal_gent --shard 0 --num-shards 4

For each row (subgraph restored from the run directory's masks_s*.pt, so the same subgraph the
explainers saw), with p = P on the full graph:
  - active links = FK links whose mask gradient at mask = 1 is non-zero (the rest cannot change P);
  - exhaustive (n_active <= --max-exhaustive): P for every subset S of the active links, kept alone
    (hard deletion of everything else). Per k: eps*_k = min over |S| <= k of |p(G_S) - p|, the
    best subset, its necessity |p - p(G minus S)|, and how many subsets are within tol of eps*_k
    (tol = max(0.1 |p - p_empty|, 1e-3));
  - greedy forward selection (every row, k <= --greedy-k): add the link that most lowers
    |p(G_S) - p|; per k the error and necessity of the greedy set.
Rows: every row with at most --max-exhaustive FK links (n_links in gnnexp_sets.csv), plus
--n-sample of the others drawn with numpy default_rng(0).
Writes into --out (default: <dir>_oracle): oracle_s<shard>.csv (one line per row, method, k) and
exhaustive_s<shard>.pt ({row: {"active": link ids, "P": p for every subset bitmask}}).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.explain import masks as M  # noqa: E402
from relgnn_gap.explain import subgraph as S  # noqa: E402
from relgnn_gap.explain.run import _flatten, _unflatten  # noqa: E402


def active_links(model, batch, ent, ets, lid_flat, n_links):
    params = {et: torch.nn.Parameter(torch.ones(batch[et].edge_index.size(1), device=lid_flat.device))
              for et in ets}
    with M.soft_edge_masks(model, params, batch, apply_sigmoid=False):
        z = M.logit(model, batch, ent)
    g = torch.autograd.grad(z, list(params.values()), allow_unused=True)
    g = torch.cat([(x if x is not None else torch.zeros_like(p)).abs().view(-1) for x, p in zip(g, params.values())])
    act = torch.zeros(n_links, device=g.device).scatter_reduce(0, lid_flat, g, "amax", include_self=False)
    return torch.nonzero(act > 0).view(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-exhaustive", type=int, default=12)
    ap.add_argument("--greedy-k", type=int, default=20)
    ap.add_argument("--n-sample", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model

    d = Path(a.dir)
    out = Path(a.out) if a.out else d.parent / f"{d.name}_oracle"
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"oracle_s{a.shard}.csv").exists():
        print(f"skip: {out}/oracle_s{a.shard}.csv exists")
        return 0
    t_start = time.time()
    L = load_checkpoint_model(a.dataset, a.task, drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()),
                              verbose=False)
    model, ent = L.model, L.task.entity_table
    model.eval()
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))]).drop_duplicates("row").set_index("row")
    sets = pd.read_csv(d / "gnnexp_sets.csv").set_index("row")  # n_links = links GNNExplainer could score
    small = sorted(sets.index[sets.n_links <= a.max_exhaustive])
    rest = sets.index[sets.n_links > a.max_exhaustive].to_numpy()
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(rest, size=min(a.n_sample, len(rest)), replace=False).tolist())
    want = (small + sample)[a.shard::a.num_shards]
    if a.limit:
        want = want[: a.limit]
    want_set = set(want)
    print(f"[oracle] {d.name}: {len(small)} small rows, {len(sample)} sampled; shard {a.shard}: {len(want)} rows",
          flush=True)

    recs = {}
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            if rec["row"] in want_set and rec["row"] not in recs:
                recs[rec["row"]] = {"meta": rec["meta"], "ets": rec["ets"]}

    lines, exh = [], {}
    for i, r in enumerate(want):
        t0 = time.time()
        batch, ets = S.restore(L, recs[r]["meta"]), recs[r]["ets"]
        lid, n_links = S.link_index(batch, ets)
        dev = batch[ent].seed_time.device
        lid_flat = _flatten(lid, ets).long().to(dev)
        A = active_links(model, batch, ent, ets, lid_flat, n_links)
        n_act = int(A.numel())

        @torch.no_grad()
        def prob(inS: torch.Tensor) -> float:  # inS: bool [n_links]
            keep = _unflatten(inS[lid_flat], batch, ets)
            return float(torch.sigmoid(M.logit(model, M.keep_edges(batch, keep), ent)))

        def as_set(idx_list) -> torch.Tensor:
            m = torch.zeros(n_links, dtype=torch.bool, device=dev)
            if len(idx_list):
                m[A[torch.as_tensor(idx_list, device=dev)]] = True
            return m

        full_act = as_set(list(range(n_act)))
        with torch.no_grad():
            p = float(torch.sigmoid(M.logit(model, batch, ent)))
        p_empty = prob(torch.zeros(n_links, dtype=torch.bool, device=dev))
        tol = max(0.1 * abs(p - p_empty), 1e-3)
        e = ents.loc[r]
        base = {"row": r, "outcome": e.outcome, "p_full": p, "p_full_stored": e.p_full, "p_empty": p_empty,
                "p_nolinks_stored": e.get("p_nolinks", np.nan), "n_links": n_links, "n_active": n_act, "tol": tol}

        if n_act <= a.max_exhaustive:
            n_sub = 1 << n_act
            P = torch.empty(n_sub)
            for b in range(n_sub):
                P[b] = prob(as_set([j for j in range(n_act) if b >> j & 1]))
            exh[r] = {"active": A.cpu(), "P": P}
            pc = torch.tensor([bin(b).count("1") for b in range(n_sub)])
            err = (P - p).abs()
            for k in range(n_act + 1):
                ok = pc <= k
                ek = float(err[ok].min())
                b = int(torch.nonzero(ok & (err == ek))[0])
                comp = (n_sub - 1) ^ b
                lines.append({**base, "method": "exhaustive", "k": k, "err": ek,
                              "necessity": abs(p - float(P[comp])), "n_near": int((ok & (err <= ek + tol)).sum()),
                              "n_cands": int(ok.sum()),
                              "links": " ".join(str(int(A[j])) for j in range(n_act) if b >> j & 1)})

        chosen: list[int] = []
        lines.append({**base, "method": "greedy", "k": 0, "err": abs(p_empty - p), "necessity": 0.0, "links": ""})
        for k in range(1, min(a.greedy_k, n_act) + 1):
            best, best_err = None, float("inf")
            for j in range(n_act):
                if j in chosen:
                    continue
                ej = abs(prob(as_set(chosen + [j])) - p)
                if ej < best_err:
                    best, best_err = j, ej
            chosen.append(best)
            nec = abs(p - prob(full_act & ~as_set(chosen)))
            lines.append({**base, "method": "greedy", "k": k, "err": best_err, "necessity": nec,
                          "links": " ".join(str(int(A[j])) for j in chosen)})
        print(f"  [{i}] row {r} {e.outcome} p={p:.4f} p_empty={p_empty:.4f} active={n_act}/{n_links} "
              f"({time.time() - t0:.1f}s)", flush=True)

    pd.DataFrame(lines).to_csv(out / f"oracle_s{a.shard}.csv", index=False)
    torch.save(exh, out / f"exhaustive_s{a.shard}.pt")
    print(f"[oracle] wrote {out} in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
