"""Summarize the F1 training-recipe grid (jobs/manifest.py f1grid).

Run where pandas is available (e.g. the relarena env on aicr):
  $ENV_RELARENA/bin/python analysis/f1_grid.py $RESULTS

Prints per-cell test / inner-val mean +- std over seeds, the main effect of each factor
(mean over all other factors and seeds, level B minus level A), the B' checkpoint under
several sampling seeds, and the reference points (paper, B, RelArena).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

TAG = re.compile(r"seed(?P<seed>\d+)_g_st(?P<st>[RP])_bs(?P<bs>\d+)_lr(?P<lr>[0-9.e-]+)_ep(?P<ep>\d+)\.csv$")


def main(root: str) -> None:
    root_p = Path(root)
    d = root_p / "FIXED" / "rel-f1__driver-dnf"
    rows = []
    for f in sorted(d.glob("seed*_g_*.csv")):
        m = TAG.search(f.name)
        if not m:
            continue
        df = pd.read_csv(f)
        r = df.iloc[0]
        rows.append({
            "stypes": {"R": "random(RelArena cache)", "P": "pinned(authors)"}[m["st"]],
            "batch": int(m["bs"]), "lr": float(m["lr"]), "epochs": int(m["ep"]),
            "seed": int(m["seed"]), "test": float(r["test_score"]), "inner_val": float(r["val_score"]),
            "fit_s": float(r.get("fit_time_refit", float("nan"))),
        })
    g = pd.DataFrame(rows)
    if g.empty:
        print("no grid results yet")
        return
    pd.set_option("display.width", 200)
    keys = ["stypes", "batch", "lr", "epochs"]
    cell = (g.groupby(keys)
              .agg(n=("test", "size"), test=("test", "mean"), test_sd=("test", "std"),
                   inner_val=("inner_val", "mean"), refit_s=("fit_s", "mean"))
              .reset_index().sort_values("test", ascending=False))
    print(f"=== cells ({len(g)} runs, {len(cell)} cells), sorted by mean test AUROC")
    print(cell.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== main effects on test AUROC (mean over everything else)")
    for k in keys:
        lv = g.groupby(k)["test"].agg(["mean", "std", "size"])
        levels = list(lv.index)
        eff = lv["mean"].iloc[-1] - lv["mean"].iloc[0] if len(levels) == 2 else float("nan")
        desc = "  ".join(f"{lev}: {lv.loc[lev, 'mean']:.4f}±{lv.loc[lev, 'std']:.4f} (n={int(lv.loc[lev, 'size'])})"
                         for lev in levels)
        print(f"  {k:8s} {desc}   effect({levels[-1]} - {levels[0]}) = {eff:+.4f}")

    print("\n=== stypes effect within each recipe (pinned - random)")
    piv = g.groupby(["batch", "lr", "epochs", "stypes"])["test"].mean().unstack("stypes")
    piv["pinned-random"] = piv.iloc[:, 0] - piv.iloc[:, 1] if piv.shape[1] == 2 else float("nan")
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))

    bp = root_p / "Bprime" / "rel-f1__driver-dnf" / "checkpoint_seeds.csv"
    if bp.exists():
        b = pd.read_csv(bp)
        print(f"\n=== B' (released checkpoint in RelArena pipeline) over {len(b)} sampling seeds: "
              f"test {b['test_score'].mean():.4f} ± {b['test_score'].std():.4f} "
              f"(min {b['test_score'].min():.4f}, max {b['test_score'].max():.4f})")
    print("\nreference: paper 0.7529 | B (official script, checkpoint) 0.7574-0.7576 | "
          "RelArena relgnn-es tuned 0.7261 / default 0.7035 | graphsage 0.7172")
    out = root_p / "f1_grid_cells.csv"
    cell.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_local")
