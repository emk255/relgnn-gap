"""Step 0: mine RelArena's checked-in seed-0 results for RelGNN (no compute).

For each focus task prints: the paper (self-reported) score, RelArena relgnn-es
default vs tuned test score, every tuning trial (inner-val score, config), and
graphsage / constant-per-entity for reference. Also prints the experimental
full-refit `relgnn` variant from experiment_results.csv.

Usage: python analysis/baseline_results.py [--relarena third_party/relarena] [--all-tasks]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

FOCUS = [
    ("rel-f1", "driver-dnf"),
    ("rel-f1", "driver-top3"),
    ("rel-stack", "user-badge"),
    ("rel-amazon", "item-churn"),
    ("rel-trial", "study-outcome"),
]
REFS = ["graphsage", "constant-per-entity"]


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def short_cfg(cfg: str) -> str:
    try:
        d = json.loads(cfg)
    except (TypeError, ValueError):
        return cfg or ""
    keys = ["channels", "num_model_layers", "num_heads", "aggr", "num_neighbors", "subgraph_type", "lr"]
    out = []
    for k in keys:
        if k in d:
            v = d[k]
            out.append(f"{k[:6]}={v:.4g}" if isinstance(v, float) else f"{k[:6]}={v}")
    return " ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relarena", default="third_party/relarena")
    ap.add_argument("--all-tasks", action="store_true")
    args = ap.parse_args()
    br = Path(args.relarena) / "baseline_results"
    res = load(br / "results.csv")
    exp = load(br / "experiment_results.csv")
    ref = load(br / "reference_results.csv")

    paper = {(r["dataset"], r["task"]): fnum(r.get("test_score")) for r in ref if r.get("model", r.get("method")) == "relgnn_MR"}

    by = defaultdict(list)
    for r in res + exp:
        by[(r["model"], r["dataset"], r["task"])].append(r)

    tasks = FOCUS
    if args.all_tasks:
        tasks = sorted({(r["dataset"], r["task"]) for r in res if r["model"] == "relgnn-es"})

    summary = []
    for ds, tk in tasks:
        print(f"\n=== {ds}/{tk}  paper relgnn={paper.get((ds, tk))}")
        for m in ["relgnn-es", "relgnn"]:
            rows = by.get((m, ds, tk), [])
            if not rows:
                continue
            print(f"  [{m}] metric={rows[0]['metric']} n_trials={rows[0]['n_trials']} device={rows[0]['device']}")
            for r in sorted(rows, key=lambda r: (r["config_tag"] != "default", -(fnum(r["val_score"]) or -1e9))):
                flag = "*" if r["selected"] in ("True", "true", "1") else " "
                ts = r["test_score"] or "-"
                err = f" ERR={r['error'][:60]}" if r.get("error") else ""
                print(
                    f"   {flag} {r['config_tag'][:8]:8s} val={fnum(r['val_score']) or float('nan'):.4f}"
                    f" test={ts[:6]:6s} fit_tune={fnum(r['fit_time_tuning']) or 0:7.0f}s  {short_cfg(r['config'])}{err}"
                )
        for m in REFS:
            rows = [r for r in by.get((m, ds, tk), []) if r["selected"] in ("True", "true", "1")]
            for r in rows:
                print(f"  [{m}] val={r['val_score'][:6]} test={r['test_score'][:6]}")
        es = by.get(("relgnn-es", ds, tk), [])
        sel = [r for r in es if r["selected"] in ("True", "true", "1")]
        dft = [r for r in es if r["config_tag"] == "default" and r["test_score"]]
        summary.append((ds, tk, paper.get((ds, tk)), sel[0]["test_score"] if sel else None, dft[0]["test_score"] if dft else None))

    print("\n=== summary (paper | relgnn-es tuned | relgnn-es default)")
    for ds, tk, p, t, d in summary:
        print(f"  {ds}/{tk:16s} {p}  {t}  {d}")


if __name__ == "__main__":
    main()
