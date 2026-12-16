"""What GNNExplainer keeps: the set of links its mask puts above a threshold (default 0.5).

  $ENV_RELARENA/bin/python analysis/gnnexp_sets.py $RESULTS/EXPLAIN/rel-f1__driver-dnf [threshold] [key]

key = the explainer to read (default gnnexplainer; e.g. gnnexplainer_global); its extra seeds are key@seed*.

GNNExplainer's masks come out two-level (a kept set near 0.8, the rest near 0.2), so its top-k is
an arbitrary slice of the kept set. This script reports, per task, from the stored masks only:
  - how two-level the masks are (share of link scores between 0.35 and 0.65)
  - the kept set's size per row, and as a share of the row's links
  - which link types and tables it keeps, against their share of all links
  - how often a link type is kept whole (every link of that type in the row kept)
  - agreement of the kept set across the three GNNExplainer seeds (Jaccard)
  - kept-set size and composition by outcome (TP/TN/FP/FN) and by context
Writes gnnexp_sets.csv (per row) and gnnexp_sets.txt into the directory.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.explain.render import links  # noqa: E402


def lt(canon) -> str:
    s, rel, d = canon
    return f"{s}.{rel[4:]}→{d}"


def main(d: str, thr: str = "0.5", key: str = "gnnexplainer") -> None:
    d, thr = Path(d), float(thr)
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))]).drop_duplicates("row")
    if "context" not in ents and (d / "context.csv").exists():
        ents = ents.merge(pd.read_csv(d / "context.csv")[["row", "context"]], on="row", how="left")
    ents = ents.set_index("row")
    rows, all_types, kept_types, mid, whole = [], Counter(), Counter(), [], Counter()
    seen = set()
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            if rec["row"] in seen or key not in rec["expl"]:
                continue
            seen.add(rec["row"])
            L = [(k, v) for k, v in links(rec, key) if v > 0]  # 0 = outside the computation graph
            if not L:
                continue
            sc = np.array([v for _, v in L])
            mid.append(((sc > 0.35) & (sc < 0.65)).mean())
            S = {k for k, v in L if v > thr}
            types = Counter(lt(k[0]) for k, _ in L)
            ktypes = Counter(lt(k[0]) for k in S)
            all_types.update(types)
            kept_types.update(ktypes)
            for t, n in ktypes.items():
                if n == types[t]:
                    whole[t] += 1
            js = []
            for n in [x for x in rec["expl"] if x.startswith(key + "@")]:
                S2 = {k for k, v in links(rec, n) if v > thr}
                js.append(len(S & S2) / max(1, len(S | S2)))
            tbl = Counter()
            for canon, x, y in S:
                tbl[canon[0]] += 1
            e = ents.loc[rec["row"]]
            rows.append({"row": rec["row"], "outcome": e.outcome, "context": e.get("context", np.nan),
                         "p_full": e.p_full, "n_links": len(L), "n_kept": len(S), "share_kept": len(S) / len(L),
                         "seed_jaccard": np.mean(js) if js else np.nan,
                         "top_kept_type": ktypes.most_common(1)[0][0] if ktypes else "",
                         "top_kept_type_share": ktypes.most_common(1)[0][1] / len(S) if S else np.nan,
                         **{f"kept_from_{t}": n / max(1, len(S)) for t, n in tbl.items()}})
    r = pd.DataFrame(rows)
    sfx = "" if key == "gnnexplainer" else f"_{key}"
    r.to_csv(d / f"gnnexp_sets{sfx}.csv", index=False)
    out = [f"{d.name} [{key}]: {len(r)} rows with links; kept = link score > {thr}",
           f"share of link scores in (0.35, 0.65): median over rows {np.median(mid):.3f}",
           "\nkept-set size per row:",
           r[["n_links", "n_kept", "share_kept"]].describe().T.to_string(float_format=lambda x: f"{x:.3g}"),
           f"rows with an empty kept set: {(r.n_kept == 0).mean():.1%}",
           f"seed agreement of the kept set (Jaccard, mean): {r.seed_jaccard.mean():.2f}",
           f"top link type's share of the kept set (median): {r.top_kept_type_share.median():.2f}"]
    tt = pd.DataFrame({"share_of_all_links": pd.Series(all_types) / sum(all_types.values()),
                       "share_of_kept": pd.Series(kept_types) / max(1, sum(kept_types.values())),
                       "rows_where_kept_whole": pd.Series(whole) / len(r)}).fillna(0)
    tt["lift"] = tt.share_of_kept / tt.share_of_all_links
    out += ["\nlink types (share of all links vs share of kept links; lift = ratio):",
            tt.sort_values("share_of_kept", ascending=False).to_string(float_format=lambda x: f"{x:.2f}")]
    out += ["\nmost common top kept link type per row:",
            (r.top_kept_type.value_counts(normalize=True).head(8) * 100).round(0).to_string()]
    for g in ("outcome", "context"):
        if r[g].notna().any():
            out += [f"\nby {g}:", r.groupby(g).agg(n=("row", "size"), n_links=("n_links", "median"),
                                                  n_kept=("n_kept", "median"), share_kept=("share_kept", "median"),
                                                  seed_jaccard=("seed_jaccard", "mean"))
                    .to_string(float_format=lambda x: f"{x:.3g}")]
    txt = "\n".join(out)
    (d / f"gnnexp_sets{sfx}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main(*sys.argv[1:])
