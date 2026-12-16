"""Figure 2 / Appendix C: one prediction explained by links and by route instances, as database rows.

  python analysis/case_study.py [--dataset rel-f1 --task driver-top3 --row 229] \
      [--base $RESULTS/EXPLAIN/rel-f1__driver-top3_bal]

--base is the task's base link run; the other runs are found by suffix:
  <base>              link Occlusion (masks + fidelity)
  <base>_pres         link Random and GNNExplainer (preservation loss)
  <base>_gent         stored subgraphs (node ids for the route units)
  <base>_gent_oracle  p and p_empty for the row
  <base>_gent_route   route-instance explainers (masks + fidelity)
Prints p, p_empty, each method's p(G_S) and U = |p(G_S) - p| / |p - p_empty| at k = 5 and 10,
then link Occlusion / GNNExplainer's top-10 links and route Occlusion / GNNExplainer's top-5
hyperedges as database rows.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.explain.render import describe, links  # noqa: E402

LINK = [("_pres", "random"), ("", "occlusion"), ("_pres", "gnnexplainer_pres")]
ROUTE = ["random_route_attn", "occlusion_route_attn", "gnnexplainer_route_pres_attn"]


def fk_name(canon) -> str:
    return f"{canon[0]}.{canon[1].replace('f2p_', '')}"


def unit_text(u: int, spec_info: dict, meta: dict, db, ent_t: str, ent_row: int) -> list[str]:
    """A route unit as rows: dim-fact-dim "dim_v[X] -> fact[f] -> dim_q[Y]" or dim-dim "src[X] -> dst[Y]".
    * marks the entity row."""
    route = spec_info["routes"][int(spec_info["route_of"][u])]
    node = int(spec_info["node_of"][u])
    gid = lambda t, x: int(meta["nodes"][t]["n_id"][x])  # noqa: E731
    star = lambda t, g: "*" if (t == ent_t and g == ent_row) else ""  # noqa: E731
    if route[0] == "dim-dim":
        s, rel, d = route[1:4]
        ei = meta["edges"][(s, rel, d)]
        gs, gd = gid(s, int(ei[0, node])), gid(d, int(ei[1, node]))
        return [f"{s}[{gs}]{star(s, gs)} -> {d}[{gd}]{star(d, gd)} via {rel}", f"    {describe(db, s, gs)}"]
    _, fact, rel_q, dim_q, dim_v, rel_v, _ = route
    gf = gid(fact, node)
    ea = meta["edges"].get((fact, rel_q, dim_q))
    eg = meta["edges"].get((dim_v, rel_v, fact))
    q = [gid(dim_q, int(y)) for x, y in zip(*ea.tolist()) if x == node] if ea is not None else []
    v = [gid(dim_v, int(x)) for x, y in zip(*eg.tolist()) if y == node] if eg is not None else []
    qs = ",".join(f"{dim_q}[{g}]{star(dim_q, g)}" for g in q) or f"{dim_q}[-]"
    vs = ",".join(f"{dim_v}[{g}]{star(dim_v, g)}" for g in v) or f"{dim_v}[-]"
    out = [f"{vs} -> {fact}[{gf}] -> {qs}", f"    {describe(db, fact, gf)}"]
    return out + [f"    {describe(db, dim_v, g)}" for g in v if not (dim_v == ent_t and g == ent_row)]


def fidelity(d: Path, row: int) -> pd.DataFrame:
    f = pd.concat([pd.read_csv(x) for x in sorted(d.glob("fidelity_s*.csv")) if x.stat().st_size > 0])
    return f[(f.row == row) & (f.nature == "hard") & f.k.isin([5, 10])]


def record(d: Path, row: int) -> dict:
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            if rec["row"] == row:
                return rec
    raise KeyError(f"row {row} not in {d}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rel-f1")
    ap.add_argument("--task", default="driver-top3")
    ap.add_argument("--row", type=int, default=229)
    ap.add_argument("--base", default=None, help="base link run dir (default $RESULTS/EXPLAIN/rel-f1__driver-top3_bal)")
    ap.add_argument("--n-links", type=int, default=10)
    ap.add_argument("--n-routes", type=int, default=5)
    a = ap.parse_args(argv)
    results = Path(os.environ.get("RESULTS")
                   or Path(os.environ.get("PROJ", Path(__file__).resolve().parents[1] / "work")) / "results")
    base, r = Path(a.base) if a.base else results / "EXPLAIN" / "rel-f1__driver-top3_bal", a.row
    run = lambda sfx: base.parent / f"{base.name}{sfx}"  # noqa: E731

    o = pd.concat([pd.read_csv(x) for x in sorted(run("_gent_oracle").glob("oracle_s*.csv"))])
    o = o[o.row == r].iloc[0]
    p, p0 = o.p_full, o.p_empty
    eff = abs(p - p0)

    from relarena.dataset import RelBenchDatasetTask

    src = RelBenchDatasetTask(a.dataset, a.task, download=True)
    task, db = src.task, src.outer_split().db_state
    seed = task.get_table("test", mask_input_cols=False).df.iloc[r]
    ent_t, ent = task.entity_table, int(seed[task.entity_col])
    print(f"row {r}: {describe(db, ent_t, ent)} at {seed[task.time_col]}, label {seed[task.target_col]}")
    print(f"p = {p:.3f}, p_empty = {p0:.3f}\n\nmethod                          k   p(G_S)   U")

    for sfx, name in LINK:
        f = fidelity(run(sfx), r)
        for _, z in f[(f.explainer == name) & (f.unit == "link")].drop_duplicates("k").iterrows():
            print(f"link  {name:25s} {z.k:3d}   {z.p_S:.3f}   {abs(z.p_S - p) / eff:.2f}")
    f = fidelity(run("_gent_route"), r)
    for name in ROUTE:
        for _, z in f[(f.explainer == name) & (f.unit == "route")].drop_duplicates("k").iterrows():
            print(f"route {name:25s} {z.k:3d}   {z.p_S:.3f}   {abs(z.p_S - p) / eff:.2f}"
                  f"   ({z.n_links_cov:.0f} links)")

    for sfx, name in LINK[1:]:
        print(f"\n--- link {name}: top {a.n_links} links (score | referencing row | referenced row)")
        for j, ((canon, x, y), v) in enumerate(links(record(run(sfx), r), name)[: a.n_links]):
            print(f"{j + 1:2d} {v:.3f} {fk_name(canon)} | {describe(db, canon[0], x)} | {describe(db, canon[2], y)}")

    rec, meta = record(run("_gent_route"), r), record(run("_gent"), r)["meta"]
    for name in ROUTE[1:]:
        e = rec["expl"][name]
        info = rec["units"][tuple(e["spec"])]
        print(f"\n--- route {name}: top {a.n_routes} hyperedges")
        for j, u in enumerate(torch.argsort(e["route"], descending=True, stable=True)[: a.n_routes].tolist()):
            print(f"{j + 1:2d} " + "\n   ".join(unit_text(u, info, meta, db, ent_t, ent)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
