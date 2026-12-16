"""Database and task statistics for the report (RelBench as installed; no model needed).

  python analysis/db_stats.py --tasks rel-f1:driver-dnf,rel-f1:driver-top3,rel-stack:user-badge,rel-stack:user-engagement

Per database (full database, all timestamps): tables, rows, feature columns (excluding primary and
foreign keys), foreign keys, time span, and per table the same. Per task: train / val / test rows,
positive rate per split, prediction window. Prints plain text and writes db_stats.json next to it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", default="db_stats.json")
    a = ap.parse_args(argv)
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    pairs = [tuple(x.split(":")) for x in a.tasks.split(",")]
    out = {"databases": {}, "tasks": {}}
    for ds in dict.fromkeys(d for d, _ in pairs):
        dset = get_dataset(ds, download=True)
        db = dset.get_db(upto_test_timestamp=False)
        tabs, tmin, tmax = {}, None, None
        for name, t in db.table_dict.items():
            keys = set(t.fkey_col_to_pkey_table) | ({t.pkey_col} if t.pkey_col else set())
            feat = [c for c in t.df.columns if c not in keys]
            tabs[name] = {"rows": len(t.df), "feature_cols": len(feat), "fkeys": len(t.fkey_col_to_pkey_table),
                          "fkey_targets": dict(t.fkey_col_to_pkey_table), "time_col": t.time_col}
            if t.time_col:
                s = t.df[t.time_col].dropna()
                if len(s):
                    tmin = s.min() if tmin is None else min(tmin, s.min())
                    tmax = s.max() if tmax is None else max(tmax, s.max())
        out["databases"][ds] = {
            "tables": len(tabs), "rows": sum(v["rows"] for v in tabs.values()),
            "feature_cols": sum(v["feature_cols"] for v in tabs.values()),
            "fkeys": sum(v["fkeys"] for v in tabs.values()),
            "start": str(tmin), "end": str(tmax),
            "val_timestamp": str(dset.val_timestamp), "test_timestamp": str(dset.test_timestamp),
            "per_table": tabs}
    for ds, tk in pairs:
        task = get_task(ds, tk, download=True)
        rec = {"entity_table": task.entity_table, "window": str(task.timedelta), "target": task.target_col}
        for split in ["train", "val", "test"]:
            df = task.get_table(split, mask_input_cols=False).df
            rec[split] = len(df)
            rec[f"{split}_pos_rate"] = float(df[task.target_col].mean())
        out["tasks"][f"{ds}/{tk}"] = rec

    for ds, d in out["databases"].items():
        print(f"== {ds}: {d['tables']} tables, {d['rows']:,} rows, {d['feature_cols']} feature cols, "
              f"{d['fkeys']} fkeys, {d['start'][:10]} .. {d['end'][:10]} (val {d['val_timestamp'][:10]}, "
              f"test {d['test_timestamp'][:10]})")
        for n, v in sorted(d["per_table"].items(), key=lambda x: -x[1]["rows"]):
            print(f"   {n:24s} rows {v['rows']:>10,}  feat {v['feature_cols']:>3}  fk {v['fkeys']}  "
                  f"-> {sorted(set(v['fkey_targets'].values()))}  time={v['time_col']}")
    for k, r in out["tasks"].items():
        print(f"== {k}: entity {r['entity_table']}, window {r['window']}, train {r['train']:,} "
              f"({r['train_pos_rate']:.3f}), val {r['val']:,} ({r['val_pos_rate']:.3f}), "
              f"test {r['test']:,} ({r['test_pos_rate']:.3f})")
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
