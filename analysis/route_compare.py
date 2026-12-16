"""Tables 2 and 5: route-instance explainers (route_explain.py) vs link explainers, on the selected rows.

  python analysis/route_compare.py --oracle $R/rel-f1__driver-dnf_gent_oracle \
      --typed $R/rel-f1__driver-dnf_pres,$R/rel-f1__driver-dnf --route $R/rel-f1__driver-dnf_gent_route

U ("share of the links' effect left unexplained") = |p(G_S) - p| / |p - p_empty|, capped at 2,
averaged over rows with |p - p_empty| >= --matter (0.01).

On the oracle rows, at k = 1, 5, 10, 20 (error = |p(G_S) - p|, necessity = |p - p(G minus S)|):
  - typed-edge explainers at unit=link (k FK links), from --typed (first dir that has each);
  - greedy links (best prefix of size <= k, as in oracle_compare.py);
  - each route explainer under unit route (k instances deleted inside their routes),
    route_proj (the links they cover, as an input subgraph) and route_link (top-k links ranked
    by route scores), named `<explainer>[<unit>]`.
Also: links / edges covered by k instances (so route k and link k line up), and how far the
route-level and projected readings of the same explanation disagree.
Writes route_compare.txt into --route.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_compare import KS, at_k, load_explainers, table  # noqa: E402


def load_route(d: Path, rows: set) -> pd.DataFrame:
    """fidelity_s*.csv. Route dirs written before the aggr_ref fix in routes.py also hold
    rescore_s*.csv (made by analysis/route_rescore.py on branch archive/exploration); their lines
    replace every (explainer, unit) they cover. A run with the current code writes none."""
    f = pd.concat([pd.read_csv(x) for x in sorted(d.glob("fidelity_s*.csv")) if x.stat().st_size > 0],
                  ignore_index=True)
    rs = [pd.read_csv(x) for x in sorted(d.glob("rescore_s*.csv")) if x.stat().st_size > 0]
    if rs:
        r = pd.concat(rs, ignore_index=True)
        cover = set(zip(r.explainer, r.unit))
        f = pd.concat([f[[(e, u) not in cover for e, u in zip(f.explainer, f.unit)]], r], ignore_index=True)
    return f[f.row.isin(rows) & f.k.isin(KS)].copy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--typed", required=True, help="comma-separated typed-edge run dirs")
    ap.add_argument("--route", required=True)
    ap.add_argument("--matter", type=float, default=0.01)
    a = ap.parse_args(argv)
    od, rd = Path(a.oracle), Path(a.route)
    o = pd.concat([pd.read_csv(x) for x in sorted(od.glob("oracle_s*.csv"))], ignore_index=True)
    info = o.drop_duplicates("row").set_index("row")
    info["links_effect"] = (info.p_full - info.p_empty).abs()
    rf = load_route(rd, set(info.index))
    rows = set(rf.row)
    o, info = o[o.row.isin(rows)], info.loc[sorted(rows)]
    typed = load_explainers([Path(x) for x in a.typed.split(",")], rows)
    route = pd.DataFrame({"row": rf.row, "method": rf.explainer + "[" + rf.unit + "]", "k": rf.k,
                          "err": (rf.p_S - rf.p_full).abs(), "necessity": (rf.p_out - rf.p_full).abs()})
    allr = pd.concat([at_k(o, "greedy"), typed, route], ignore_index=True)
    matter = info.index[info.links_effect >= a.matter]
    m = allr[allr.row.isin(matter)].merge(info.links_effect, left_on="row", right_index=True)
    m["unexplained"] = (m.err / m.links_effect).clip(upper=2)

    chk = pd.concat([pd.read_csv(x) for x in sorted(rd.glob("checks_s*.csv"))], ignore_index=True)
    dcols = [c for c in ("d_keepall", "d_soft_ones", "d_removeall", "d_dimdim", "d_tied") if c in chk]
    out = [f"{rd.name}: {len(rows)} oracle rows (links matter in {len(matter)}); active links median "
           f"{info.n_active.median():.0f}",
           "checks, max over rows (per gate / per_layer):",
           chk.groupby(["gate", "per_layer"])[dcols].max().to_string(float_format=lambda x: f"{x:.1e}"),
           f"hook calls as expected: {(chk.hook_calls == chk.hook_expected).mean():.0%} of rows x specs",
           "units per row (median): " + chk.groupby(["gate", "per_layer"]).n_inst.median().to_string(),
           "\n=== mean |p(G_S) - p| at k (lower = more sufficient)", table(allr, "err"),
           "\n=== mean necessity |p - p(G minus S)| at k", table(allr, "necessity"),
           "\n=== rows where links matter: mean share of the links' effect left unexplained", table(m, "unexplained")]

    r = rf[rf.unit == "route"]
    cov = r.pivot_table(index="explainer", columns="k", values=["n_links_cov", "n_edges_cov"], aggfunc="median")
    out += ["\n=== coverage of k route units (median distinct FK links / directed edges they own)",
            cov.to_string(float_format=lambda x: f"{x:.0f}")]
    p = rf[rf.unit.isin(["route", "route_proj"])].pivot_table(index=["row", "explainer", "k"], columns="unit",
                                                               values=["p_S", "p_out", "p_full"])
    dis = pd.DataFrame({"keep_gap": (p["p_S"]["route"] - p["p_S"]["route_proj"]).abs(),
                        "remove_gap": (p["p_out"]["route"] - p["p_out"]["route_proj"]).abs(),
                        "route_better": ((p["p_S"]["route"] - p["p_full"]["route"]).abs()
                                         < (p["p_S"]["route_proj"] - p["p_full"]["route"]).abs())}).reset_index()
    out += ["\n=== same explanation read inside routes vs as an input subgraph (route vs route_proj): "
            "mean |p_S difference|, mean |p_out difference|, share of rows where the route reading is more sufficient",
            dis.groupby(["explainer", "k"])[["keep_gap", "remove_gap", "route_better"]].mean()
            .unstack("k").to_string(float_format=lambda x: f"{x:.3f}")]
    txt = "\n".join(out)
    (rd / "route_compare.txt").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
