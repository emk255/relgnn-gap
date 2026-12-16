"""Table 1: test AUROC of RelGNN, from the run outputs and RelArena's checked-in numbers.

  python3 analysis/table1.py [--results $RESULTS] [--latex]

Columns -> source (rel-stack runs drop AcceptedAnswerId, hence the _noAcceptedAnswerId dirs):
  RelGNN paper          third_party/relarena/baseline_results/reference_results.csv, model relgnn_MR
  Authors' eval         $RESULTS/B_rb2[_noAcceptedAnswerId]/<ds>__<task>/checkpoint.csv   (official_eval)
  RelArena eval         $RESULTS/Bprime[_noAcceptedAnswerId]/<ds>__<task>/checkpoint.csv  (eval_checkpoint)
  Authors' config       $RESULTS/C1/<ds>__<task>/seed0.csv                                (run --variant C1)
  Search tuned/default  $RESULTS/D/<ds>__<task>/seed0.csv: the selected row / config_tag "default"
  RelArena reported     third_party/relarena/baseline_results/results.csv, relgnn-es seed 0, same rows
Footnote (driver-dnf, relbench 1.1.0): $RESULTS/B_rb1/rel-f1__driver-dnf/checkpoint.csv.
Missing outputs print as "-". Values are rounded half-up to 3 decimals.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from relgnn_gap.configs import TASKS  # noqa: E402

BASELINES = ROOT / "third_party/relarena/baseline_results"
COLS = ["RelGNN paper", "Authors' eval", "RelArena eval", "Authors' config",
        "Search tuned", "Search default", "RelArena tuned", "RelArena default"]
DROP = {"rel-stack": "_noAcceptedAnswerId"}


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score(rs: list[dict], **match) -> float | None:
    for r in rs:
        if all(str(r.get(k)) == str(v) for k, v in match.items()) and r.get("test_score"):
            return float(r["test_score"])
    return None


def fmt(x: float | None) -> str:
    return "-" if x is None else str(Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def table(results: Path) -> list[tuple[str, list[str]]]:
    ref = rows(BASELINES / "reference_results.csv")
    rel = [r for r in rows(BASELINES / "results.csv") if r["model"] == "relgnn-es" and r["seed"] == "0"]
    out = []
    for ds, tk in TASKS:
        d, sfx = f"{ds}__{tk}", DROP.get(ds, "")
        D = rows(results / "D" / d / "seed0.csv")
        rr = [r for r in rel if r["dataset"] == ds and r["task"] == tk]
        vals = [
            score(ref, model="relgnn_MR", dataset=ds, task=tk),
            score(rows(results / f"B_rb2{sfx}" / d / "checkpoint.csv")),
            score(rows(results / f"Bprime{sfx}" / d / "checkpoint.csv")),
            score(rows(results / "C1" / d / "seed0.csv")),
            score(D, selected="True"),
            score(D, config_tag="default"),
            score(rr, selected="True"),
            score(rr, config_tag="default"),
        ]
        out.append((f"{ds}/{tk}", [fmt(v) for v in vals]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS") or str(Path(os.environ.get("PROJ", ROOT / "work")) / "results"))
    ap.add_argument("--latex", action="store_true", help="LaTeX rows instead of markdown")
    a = ap.parse_args(argv)
    results = Path(a.results)
    t = table(results)
    if a.latex:
        for name, v in t:
            print(f"\\quad {name.split('/')[1]:16s} & " + " & ".join(v) + " \\\\")
    else:
        print("| Task | " + " | ".join(COLS) + " |")
        print("|---" * (len(COLS) + 1) + "|")
        for name, v in t:
            print(f"| {name} | " + " | ".join(v) + " |")
    rb1 = score(rows(results / "B_rb1" / "rel-f1__driver-dnf" / "checkpoint.csv"))
    print(f"\nFootnote: authors' eval on relbench 1.1.0 (B_rb1), driver-dnf: {fmt(rb1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
