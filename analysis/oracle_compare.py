"""Helpers for route_compare.py: link-explainer lines from fidelity_s*.csv, greedy-oracle lines at k,
and mean-by-method tables.

Error = |p(G_S) - p| with S = the explainer's top-k FK links kept alone (hard deletion of the rest),
necessity = |p - p(G minus S)|. Each explainer is taken from the first run directory that has it;
all runs share rows and subgraphs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KS = (1, 5, 10, 20)


def load_explainers(runs: list[Path], rows: set) -> pd.DataFrame:
    seen, parts = set(), []
    for d in runs:
        f = pd.concat([pd.read_csv(x) for x in sorted(d.glob("fidelity_s*.csv")) if x.stat().st_size > 0],
                      ignore_index=True)
        f = f[(f.unit == "link") & (f.nature == "hard") & f.k.isin(KS) & f.row.isin(rows)]
        f = f[~f.explainer.isin(seen)].drop_duplicates(["row", "explainer", "k"])
        seen |= set(f.explainer)
        parts.append(pd.DataFrame({"row": f.row, "method": f.explainer, "k": f.k,
                                   "err": (f.p_S - f.p_full).abs(), "necessity": (f.p_out - f.p_full).abs()}))
    return pd.concat(parts, ignore_index=True)


def at_k(o: pd.DataFrame, method: str) -> pd.DataFrame:
    """Oracle error at each k in KS; a k beyond the row's active links takes the last k (all links).
    Greedy takes its best prefix of size <= k (adding a link can raise the error), as exhaustive does."""
    m = o[o.method == method]
    out = []
    for r, g in m.groupby("row"):
        g = g.set_index("k").sort_index()
        for k in KS:
            kk = g.loc[: min(k, g.index.max()), "err"].idxmin() if method == "greedy" else min(k, g.index.max())
            out.append({"row": r, "method": method, "k": k, "err": g.loc[kk, "err"], "necessity": g.loc[kk, "necessity"]})
    return pd.DataFrame(out)


def table(df: pd.DataFrame, val: str, order=None) -> str:
    t = df.pivot_table(index="method", columns="k", values=val, aggfunc="mean")
    t = t.reindex(columns=list(KS))
    t = t.sort_values(KS[2]) if order is None else t.reindex(order)
    return t.to_string(float_format=lambda x: f"{x:.4f}")
