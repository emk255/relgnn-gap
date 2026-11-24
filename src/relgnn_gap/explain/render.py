"""Case studies: show an explanation as database rows.

  python -m relgnn_gap.explain.render --dataset rel-f1 --task driver-dnf \
      --dir $RESULTS/EXPLAIN/rel-f1__driver-dnf --explainer gnnexplainer --k 10 [--rows 12,40] [--per-outcome 2]

For each chosen entity: the seed row, its prediction and label, then the top-k foreign-key
links of the explanation, each shown as the referencing row and the referenced row (a few
readable columns each). Writes cases_<explainer>_k<k>.md into --dir.

Node -> row: a subgraph node of table t with global id g (meta n_id) is row g of the censored
database table (make_pkey_fkey_graph indexes nodes by row position; checked against the
primary key, which relbench re-indexes to 0..n-1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MAX_COLS = 6
MAX_STR = 40
# Readable columns per table (others are shown only if these are absent).
PREFERRED = {
    "results": ["date", "grid", "positionOrder", "statusId", "points", "laps"],
    "qualifying": ["date", "position", "number"],
    "standings": ["date", "position", "points", "wins"],
    "constructor_standings": ["date", "position", "points", "wins"],
    "constructor_results": ["date", "points"],
    "races": ["name", "year", "round", "date"],
    "drivers": ["forename", "surname", "nationality"],
    "constructors": ["name", "nationality"],
    "circuits": ["name", "country"],
    "posts": ["CreationDate", "PostTypeId", "Title", "Tags"],
    "votes": ["CreationDate", "VoteTypeId"],
    "badges": ["Date", "Name", "Class", "TagBased"],
    "comments": ["CreationDate", "Text"],
    "postHistory": ["CreationDate", "PostHistoryTypeId"],
    "postLinks": ["CreationDate", "LinkTypeId"],
    "users": ["CreationDate", "DisplayName", "Location"],
}


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.4g}"
    if isinstance(v, pd.Timestamp):
        return str(v.date())
    s = str(v)
    return s if len(s) <= MAX_STR else s[: MAX_STR - 1] + "…"


def describe(db, table: str, row: int, skip_keys: bool = True) -> str:
    t = db.table_dict[table]
    r = t.df.iloc[row]
    if t.pkey_col is not None:
        assert int(r[t.pkey_col]) == row, (table, row, r[t.pkey_col])
    cols = [c for c in PREFERRED.get(table, []) if c in t.df.columns]
    if not cols:
        cols = [c for c in t.df.columns
                if not (skip_keys and (c == t.pkey_col or c in t.fkey_col_to_pkey_table))]
        if t.time_col in cols:  # time first
            cols = [t.time_col] + [c for c in cols if c != t.time_col]
    parts = [f"{c}={_fmt(r[c])}" for c in cols[:MAX_COLS] if _fmt(r[c]) != ""]
    return f"{table}[{row}] " + ", ".join(parts)


def links(rec, explainer: str):
    """FK links with their max score over the link's directed edges (global row ids)."""
    meta, ets = rec["meta"], rec["ets"]
    best: dict = {}
    for et in ets:
        s, rel, d = et
        ei = meta["edges"][et]
        sc = rec["expl"][explainer]["edge"][et]
        if rel.startswith("rev_"):
            canon, a, b = (d, rel[4:], s), ei[1], ei[0]
        else:
            canon, a, b = et, ei[0], ei[1]
        ga = meta["nodes"][canon[0]]["n_id"][a].tolist()
        gb = meta["nodes"][canon[2]]["n_id"][b].tolist()
        for x, y, v in zip(ga, gb, sc.tolist()):
            key = (canon, x, y)
            if v > best.get(key, -np.inf):
                best[key] = v
    return sorted(best.items(), key=lambda kv: -kv[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--explainer", default="gnnexplainer")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rows", default="", help="comma list of test-table rows (default: pick per outcome)")
    ap.add_argument("--per-outcome", type=int, default=2)
    a = ap.parse_args(argv)

    from relarena.dataset import RelBenchDatasetTask

    d = Path(a.dir)
    source = RelBenchDatasetTask(a.dataset, a.task, download=True)
    task, db = source.task, source.outer_split().db_state
    test = task.get_table("test", mask_input_cols=False).df
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))], ignore_index=True)
    recs = {}
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            recs[rec["row"]] = rec
    ents = ents[ents.row.isin(recs)]
    if a.rows:
        chosen = [int(r) for r in a.rows.split(",")]
    else:  # most confident per outcome (largest |p - 0.5| margin)
        ents = ents.assign(conf=(ents.p_full - 0.5).abs())
        chosen = [int(r) for o in ("TP", "TN", "FP", "FN")
                  for r in ents[ents.outcome == o].sort_values("conf", ascending=False).row.head(a.per_outcome)]

    lines = [f"# {a.dataset}/{a.task}: {a.explainer}, top-{a.k} foreign-key links\n"]
    for r in chosen:
        rec, e = recs[r], ents[ents.row == r].iloc[0]
        if a.explainer not in rec["expl"]:
            continue
        seed = test.iloc[r]
        ent_row = int(seed[task.entity_col])
        lines.append(f"## test row {r}: {e.outcome}, p={e.p_full:.3f}, label={int(e.y)}")
        lines.append(f"Seed: {describe(db, task.entity_table, ent_row)} at {_fmt(seed[task.time_col])}  ")
        lines.append(f"Subgraph: {int(e.n_nodes)} rows, {int(e.n_links)} links. "
                     f"Explainer time {rec['expl'][a.explainer]['seconds']:.1f}s\n")
        lines.append("| # | score | link | referencing row | referenced row |")
        lines.append("|---|---|---|---|---|")
        for i, ((canon, x, y), v) in enumerate(links(rec, a.explainer)[: a.k], 1):
            s, rel, dd = canon
            lines.append(f"| {i} | {v:.3g} | {s}.{rel[4:]} → {dd} | {describe(db, s, x)} | {describe(db, dd, y)} |")
        col = rec["expl"][a.explainer].get("col")
        if col:
            flat = [(nt, c, float(v)) for nt, vs in col.items() for c, v in zip(rec["col_names"][nt], vs.tolist())]
            top = sorted(flat, key=lambda t: -t[2])[:8]
            lines.append("\nTop columns: " + ", ".join(f"{nt}.{c} ({v:.2f})" for nt, c, v in top))
        lines.append("")
    out = d / f"cases_{a.explainer}_k{a.k}.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
