"""Show explanations as database rows (used by analysis/case_study.py and gnnexp_sets.py).

Node -> row: a subgraph node of table t with global id g (meta n_id) is row g of the censored
database table (make_pkey_fkey_graph indexes nodes by row position; checked against the
primary key, which relbench re-indexes to 0..n-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
