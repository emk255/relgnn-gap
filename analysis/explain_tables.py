"""Tables 2 and 5 and the hyperedge coverage numbers, read from the three route_compare.txt files.

  python3 analysis/explain_tables.py [--explain $RESULTS/EXPLAIN] [--latex]

For each task, reads <explain>/<run>_gent_route/route_compare.txt (or <explain>/<run>_gent_route.txt).
Values are U at k = 5 / 10, from the section "rows where links matter: mean share of the links'
effect left unexplained", rounded half-up to 2 decimals:
  Table 2, FK link          random, occlusion, gnnexplainer_pres  (link explainers, unit link)
  Table 2, route instance   <x>_attn[route]       (hyperedges kept inside their routes)
  Table 5                   <x>_attn[route_proj]  (the hyperedges' links kept on the input graph)
Coverage: median distinct FK links covered by the top-k hyperedges (n_links_cov).
"""

from __future__ import annotations

import argparse
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("driver-dnf", "rel-f1__driver-dnf_gent_route"),
         ("driver-top3", "rel-f1__driver-top3_bal_gent_route"),
         ("user-engagement", "rel-stack__user-engagement_bal_gent_route")]
KS = ("5", "10")
LINK = [("Random", "random"), ("Occlusion", "occlusion"), ("GNNExplainer", "gnnexplainer_pres")]
ROUTE = [("Random", "random_route_attn"), ("Occlusion", "occlusion_route_attn"),
         ("GNNExplainer (ours)", "gnnexplainer_route_pres_attn")]
U_SECTION = "=== rows where links matter"
COV_SECTION = "=== coverage of k route units"


def section(txt: str, title: str) -> list[str]:
    lines = txt.split("\n")
    i = next(j for j, l in enumerate(lines) if l.startswith(title))
    out = []
    for l in lines[i + 1:]:
        if not l.strip() or l.startswith("==="):
            break
        out.append(l)
    return out


def u_values(txt: str) -> dict[str, dict[str, float]]:
    """method -> {k: U} from the unexplained-share section."""
    lines = section(txt, U_SECTION)
    ks = lines[0].split()[1:]  # "k  1  5  10  20"
    out = {}
    for l in lines[2:]:
        name, *vals = l.split()
        out[name] = dict(zip(ks, map(float, vals)))
    return out


def coverage(txt: str) -> dict[str, dict[str, float]]:
    """explainer -> {k: median n_links_cov}."""
    lines = section(txt, COV_SECTION)
    head, ks = lines[0], lines[1].split()[1:]
    n = len(ks) // 2
    off = 0 if head.index("n_links_cov") < head.index("n_edges_cov") else n
    out = {}
    for l in lines[3:]:
        name, *vals = l.split()
        out[name] = dict(zip(ks[off:off + n], map(float, vals[off:off + n])))
    return out


def r2(x: float | None) -> str:
    return "-" if x is None else str(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def read(explain: Path, run: str) -> str | None:
    for p in (explain / run / "route_compare.txt", explain / f"{run}.txt"):
        if p.exists():
            return p.read_text()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", default=str(Path(os.environ.get("RESULTS") or Path(os.environ.get("PROJ", ROOT / "work")) / "results")
                                 / "EXPLAIN"),
                    help="$RESULTS/EXPLAIN (or a folder of <run>.txt copies)")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args(argv)
    texts = {t: read(Path(a.explain), run) for t, run in TASKS}
    U = {t: (u_values(x) if x else {}) for t, x in texts.items()}
    C = {t: (coverage(x) if x else {}) for t, x in texts.items()}

    def cells(key: str) -> list[str]:
        return [" / ".join(r2(U[t].get(key, {}).get(k)) for k in KS) for t, _ in TASKS]

    def emit(title: str, rows: list[tuple[str, list[str]]]) -> None:
        print(f"\n{title}  (U at k = 5 / 10)")
        if a.latex:
            for label, c in rows:
                print(f"{label} & " + " & ".join(c) + " \\\\")
            return
        print("| Unit | Method | " + " | ".join(t for t, _ in TASKS) + " |")
        print("|---" * (len(TASKS) + 2) + "|")
        for label, c in rows:
            unit, method = label.split(": ")
            print(f"| {unit} | {method} | " + " | ".join(c) + " |")

    emit("Table 2", [(f"FK link: {m}", cells(k)) for m, k in LINK]
         + [(f"Route instance: {m}", cells(f"{k}[route]")) for m, k in ROUTE])
    emit("Table 5", [(f"Route instance (links): {m}", cells(f"{k}[route_proj]")) for m, k in ROUTE])
    print("\nCoverage: median distinct FK links in the top-k hyperedges (k = 5 / 10)")
    for m, k in ROUTE:
        print(f"  {m:20s} " + "   ".join(
            f"{t} " + " / ".join(f"{C[t].get(k, {}).get(kk, float('nan')):.0f}" for kk in KS) for t, _ in TASKS))
    missing = [t for t, x in texts.items() if x is None]
    if missing:
        print(f"\nmissing route_compare.txt for: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
