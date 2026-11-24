"""Summarize a relgnn-es-patched diagnostic log (<run>.diag.jsonl) epoch by epoch.

Per phase (inner = tuning, outer = final fit): mean train loss, val AUROC (the score early
stopping uses), the prediction spread of each pass, and, for the outer phase when
RELGNN_GAP_DIAG_TEST was set, the AUROC on the labelled test table after that epoch.
Marks the epoch early stopping keeps (last epoch with the best val, ties go to the later one
as in RelArena's `>=`).

  $ENV_RELARENA/bin/python analysis/diag_summary.py $RESULTS/DIAG/rel-stack__user-badge/seed0.diag.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict


def main(path: str) -> None:
    recs = [json.loads(line) for line in open(path)]
    by_phase: dict[str, dict[int, dict]] = defaultdict(lambda: defaultdict(dict))
    starts = [r for r in recs if r["kind"] == "start"]
    for s in starts:
        print(f"start phase={s.get('phase')} device={s.get('device')} config={s.get('config')}")
    for r in recs:
        ph, ep, k = r.get("phase"), r.get("epoch"), r["kind"]
        row = by_phase[ph][ep]
        if k == "train":
            row["loss"], row["steps"] = r["train_loss"], r["steps"]
        elif k == "val_score":
            row["val"] = r["score"]
        elif k == "test_probe":
            row["test"], row["test_pred_std"] = r["test_auroc"], r["pred_std"]
        elif k == "infer":
            row.setdefault("infer", []).append((r["n"], r["pred_mean"], r["pred_std"]))
    for ph, eps in by_phase.items():
        vals = {e: r["val"] for e, r in eps.items() if "val" in r}
        best = max(sorted(vals), key=lambda e: (vals[e], e)) if vals else None
        print(f"\n=== phase {ph}  (early stopping keeps epoch {best})")
        print(f"{'ep':>3} {'steps':>5} {'loss':>7} {'val':>7} {'test':>7}  inference passes (n, mean, std)")
        for e in sorted(eps, key=lambda x: (x is None, x)):
            r = eps[e]
            f = lambda k: f"{r[k]:.4f}" if k in r else "     - "
            mark = " <" if e == best else ""
            inf = "  ".join(f"({n}, {m:.3f}, {s:.3f})" for n, m, s in r.get("infer", []))
            print(f"{str(e):>3} {r.get('steps', '-'):>5} {f('loss'):>7} {f('val'):>7} {f('test'):>7}  {inf}{mark}")


if __name__ == "__main__":
    main(sys.argv[1])
