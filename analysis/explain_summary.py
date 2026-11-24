"""Summarize an explanation run (src/relgnn_gap/explain/run.py) for one task.

  $ENV_RELARENA/bin/python analysis/explain_summary.py $RESULTS/EXPLAIN/rel-f1__driver-dnf

Writes into that directory:
  summary_fidelity.csv   explainer x unit x nature x k: mean fid+/fid- and characterization
                         (prob and acc; model and phenomenon focus)
  summary_by_outcome.csv the same at unit=link, nature=hard, split by TP/FP/TN/FN
  readout_edges.csv      per explainer: share of (normalized) edge-mask mass by relation,
                         by table, by hop from the seed and by age of the linked row
  readout_columns.csv    per explainer: mean column-mask score per (table, column)
  stability.csv          GNNExplainer top-k link overlap (Jaccard) across init seeds
and prints the headline tables.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.explain.metrics import summarize  # noqa: E402

AGE_BINS = [-np.inf, 30, 90, 365, 3 * 365, np.inf]
AGE_LABELS = ["<30d", "30-90d", "90d-1y", "1-3y", ">3y"]


def relation(et) -> str:
    s, rel, d = et
    return f"{d}<-{s}.{rel[8:]}" if rel.startswith("rev_f2p_") else f"{s}.{rel[4:]}->{d}"




def topk_links(edge_scores, meta, ets, k):
    keys, score = [], []
    for et in ets:
        s, rel, d = et
        ei = meta["edges"][et]
        canon = (d, rel[4:], s) if rel.startswith("rev_") else et
        a, b = (ei[1], ei[0]) if rel.startswith("rev_") else (ei[0], ei[1])
        gid_a = meta["nodes"][canon[0]]["n_id"][a]
        gid_b = meta["nodes"][canon[2]]["n_id"][b]
        for x, y, v in zip(gid_a.tolist(), gid_b.tolist(), edge_scores[et].tolist()):
            keys.append((canon, x, y))
            score.append(v)
    best: dict = {}
    for key, v in zip(keys, score):
        best[key] = max(v, best.get(key, -np.inf))
    return set(sorted(best, key=lambda q: -best[q])[:k])


def main(d: str) -> None:
    d = Path(d)
    fid = pd.concat([pd.read_csv(f) for f in sorted(d.glob("fidelity_s*.csv")) if f.stat().st_size],
                    ignore_index=True)
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))], ignore_index=True)
    pd.set_option("display.width", 220)
    print(f"entities: {len(ents)} ({(ents.n_edges_used == 0).sum()} with no edges, skipped); "
          f"outcomes {ents.outcome.value_counts().to_dict()}")

    sm = summarize(fid, ["explainer", "unit", "nature", "k"])
    sm.to_csv(d / "summary_fidelity.csv", index=False)
    show = ["explainer", "k", "n", "model_fid+_prob", "model_fid-_prob", "model_charact_prob", "model_charact_acc",
            "phen_charact_acc"]
    for unit in ("link", "edge"):
        print(f"\n=== unit={unit}, nature=hard (characterization: harmonic mean of fid+ and 1-fid-)")
        t = sm[(sm.unit == unit) & (sm.nature == "hard")]
        print(t[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    so = summarize(fid[(fid.unit == "link") & (fid.nature == "hard")], ["explainer", "outcome", "k"])
    so.to_csv(d / "summary_by_outcome.csv", index=False)
    print("\n=== unit=link, hard, k=10, by outcome: model_charact_prob")
    k10 = so[so.k == 10].pivot(index="explainer", columns="outcome", values="model_charact_prob")
    print(k10.to_string(float_format=lambda x: f"{x:.3f}"))

    # Split by whether the entity's links support or oppose its prediction (explain/context.py):
    # from the run itself (newer runs) or from context.csv written post hoc.
    ctx = None
    if "context" in ents.columns and ents["context"].notna().all():
        ctx = ents[["row", "context", "context_effect", "p_nolinks"]]
    elif (d / "context.csv").exists():
        ctx = pd.read_csv(d / "context.csv")[["row", "context", "context_effect", "p_nolinks"]]
    if ctx is not None:
        e2 = ents.drop(columns=[c for c in ("context", "context_effect", "p_nolinks") if c in ents]).merge(ctx, on="row")
        print("\n=== does the history support or oppose the prediction? (entities, by outcome)")
        print(e2.groupby(["context", "outcome"]).size().unstack(fill_value=0).to_string())
        print(f"mean P(DNF-or-class-1): full {e2.p_full.mean():.3f}, no links {e2.p_nolinks.mean():.3f}")
        fc = fid.merge(ctx[["row", "context"]], on="row")
        sc = summarize(fc[(fc.unit == "link") & (fc.nature == "hard")], ["explainer", "context", "k"])
        sc.to_csv(d / "summary_by_context.csv", index=False)
        for k in (10, 50):
            print(f"\n=== unit=link, hard, k={k}, by context: model_charact_prob (n entities in brackets)")
            t = sc[sc.k == k]
            p = t.pivot(index="explainer", columns="context", values="model_charact_prob")
            n = t.pivot(index="explainer", columns="context", values="n").iloc[0]
            p.columns = [f"{c} [{int(n[c])}]" for c in p.columns]
            print(p.to_string(float_format=lambda x: f"{x:.3f}"))

    # relational read-outs from the stored masks
    rows_e, rows_c, rows_s = [], [], []
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            meta, ets = rec["meta"], rec["ets"]
            seed_t = float(meta["seed_time"][0])
            for name, ex in rec["expl"].items():
                if "@" in name:
                    continue
                es = ex["edge"]
                tot = sum(float(v.clamp_min(0).sum()) for v in es.values()) or 1.0
                for et in ets:
                    v = es[et].clamp_min(0)
                    if v.numel() == 0:
                        continue
                    s, rel, dd = et
                    fact = dd if rel.startswith("rev_") else s  # the referencing (fact) row's table
                    fi = 1 if rel.startswith("rev_") else 0
                    t = meta["nodes"][fact].get("time")
                    if t is not None:
                        age = (seed_t - t[meta["edges"][et][fi]].double()).numpy() / 86400.0
                        ab = pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(str)
                    else:
                        ab = np.array(["no time"] * v.numel())
                    for lab in np.unique(ab):
                        m = ab == lab
                        rows_e.append({"row": rec["row"], "explainer": name, "relation": relation(et),
                                       "table": fact, "age": lab, "mass": float(v[torch.from_numpy(m)].sum()) / tot})
                if ex.get("col"):
                    for nt, cv in ex["col"].items():
                        for cname, val in zip(rec["col_names"][nt], cv.tolist()):
                            rows_c.append({"row": rec["row"], "explainer": name, "table": nt, "column": cname,
                                           "score": val})
            seeds = [n for n in rec["expl"] if n == "gnnexplainer" or n.startswith("gnnexplainer@")]
            for k in (5, 10, 20):
                sets = {n: topk_links(rec["expl"][n]["edge"], meta, ets, k) for n in seeds}
                for i, a in enumerate(seeds):
                    for b in seeds[i + 1:]:
                        u = sets[a] | sets[b]
                        rows_s.append({"row": rec["row"], "k": k, "pair": f"{a}|{b}",
                                       "jaccard": len(sets[a] & sets[b]) / len(u) if u else 1.0})
    re_ = pd.DataFrame(rows_e)
    if len(re_):
        n_ent = re_.groupby("explainer").row.nunique()
        out = []
        for key in ("relation", "table", "age"):
            g = re_.groupby(["explainer", key]).mass.sum().div(n_ent, level="explainer").rename("share").reset_index()
            g["by"] = key
            out.append(g.rename(columns={key: "group"}))
        ro = pd.concat(out)
        ro.to_csv(d / "readout_edges.csv", index=False)
        for key in ("table", "age", "relation"):
            print(f"\n=== share of edge-mask mass by {key} (mean over entities)")
            p = ro[ro.by == key].pivot(index="group", columns="explainer", values="share")
            print(p.to_string(float_format=lambda x: f"{x:.3f}"))
    rc = pd.DataFrame(rows_c)
    if len(rc):
        c = rc.groupby(["explainer", "table", "column"]).score.mean().reset_index()
        c.to_csv(d / "readout_columns.csv", index=False)
        for name in ("gnnexplainer", "saliency", "ig"):
            t = c[c.explainer == name]
            if len(t):
                # rank within explainer after per-explainer normalization
                t = t.assign(score=t.score / t.score.max()).sort_values("score", ascending=False)
                print(f"\n=== top columns by {name} (normalized mean score)")
                print(t.head(12)[["table", "column", "score"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    rs = pd.DataFrame(rows_s)
    if len(rs):
        rs.to_csv(d / "stability.csv", index=False)
        print("\n=== GNNExplainer top-k link Jaccard across init seeds (mean)")
        print(rs.groupby("k").jaccard.agg(["mean", "std", "size"]).to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(sys.argv[1])
