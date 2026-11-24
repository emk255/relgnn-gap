"""Collect runs A-E into one per-task table and the gap steps between them.

python analysis/collect.py results_local            (after ./sync.sh pull)

Columns (test AUROC; mean +- std over seeds where there are several):
  A        paper (self-reported)
  B_rb1    released checkpoint, official script, relbench 1.1.0
  B_rb2    released checkpoint, official script, relbench 2.1.2          (data version)
  Bprime   released checkpoint inside RelArena's graph/inference path     (pipeline)
  C1       relgnn-es trained with authors' config, batch 512              (training recipe)
  C2       relgnn-es-patched, authors' config incl. batch size            (batch/space limits)
  D        relgnn-es 10-trial RelArena search (seeds 0-2)                 (budget)
  E50      best inner-val of 5 pooled shards (50 sampled + default), refit seeds 0-2
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.configs import PAPER, RELARENA_SEED0, TASKS  # noqa: E402


def _selected_test(f: Path) -> tuple[float | None, float | None]:
    df = pd.read_csv(f)
    sel = df[df["selected"].astype(str).str.lower() == "true"]
    row = sel.iloc[0] if len(sel) else df.iloc[0]
    return row.get("test_score"), row.get("val_score")


def _fmt(xs: list[float]) -> str:
    xs = [x for x in xs if x is not None and pd.notna(x)]
    if not xs:
        return "-"
    s = pd.Series(xs, dtype=float)
    return f"{s.mean():.4f}" if len(s) == 1 else f"{s.mean():.4f}±{s.std():.4f} (n={len(s)})"


def main(root: str) -> None:
    root_p = Path(root)
    rows = []
    for ds, tk in TASKS:
        key = f"{ds}__{tk}"
        r = {"task": f"{ds}/{tk}", "A": f"{PAPER[(ds, tk)]:.4f}"}
        for v in ["B_rb1", "B_rb2"]:
            f = root_p / v / key / "checkpoint.csv"
            r[v] = _fmt([pd.read_csv(f)["test_score"].iloc[0]]) if f.exists() else "-"
        f = root_p / "Bprime" / key / "checkpoint.csv"
        if f.exists():
            d = pd.read_csv(f).iloc[0]
            r["Bprime"] = _fmt([d.get("test_score")]) if d["load_ok"] else "load-fail"
        else:
            r["Bprime"] = "-"
        for v, pattern, seeds in [("C1", "seed{s}.csv", 3), ("C2", "seed{s}.csv", 3),
                                  ("D", "seed{s}.csv", 3)]:
            tests, vals = [], []
            for s in range(seeds):
                f = root_p / v / key / pattern.format(s=s)
                if f.exists():
                    t, val = _selected_test(f)
                    tests.append(t)
                    vals.append(val)
            r[v] = _fmt(tests)
            r[f"{v}_innerval"] = _fmt(vals)
        tests = []
        for s in range(3):
            f = root_p / "FIXED" / key / f"seed{s}_E50.csv"
            if f.exists():
                tests.append(_selected_test(f)[0])
        r["E50"] = _fmt(tests)
        r["RelArena_s0"] = f"{RELARENA_SEED0[(ds, tk)][0]:.4f}"
        rows.append(r)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False))
    table.to_csv(root_p / "gap_table.csv", index=False)
    print(f"\nwrote {root_p / 'gap_table.csv'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_local")
