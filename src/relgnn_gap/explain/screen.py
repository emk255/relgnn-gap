"""Screen a task for explanation studies, with forward passes only (no explainers).

  python -m relgnn_gap.explain.screen --dataset rel-f1 --task driver-top3 --n 200

For the released RelGNN checkpoint on RelArena's outer split it records:
  - test AUROC on the full test table (does the checkpoint reproduce?);
  - two thresholds chosen on outer-val: F1-optimal (what run.py uses) and balanced
    (Youden's J = max TPR - FPR), and how balanced the test predictions are under each;
  - for n random test rows, each sampled once (batch_size=1): P(class 1) on the full
    subgraph and with every link removed, the number of links, and one forward's time;
  - under each threshold, whether the row's links support, oppose or do not affect its
    prediction (explain/context.py).
Writes $RESULTS/EXPLAIN_SCREEN/<ds>__<task>/{rows.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    from sklearn.metrics import roc_auc_score

    from relgnn_gap.explain import context as C
    from relgnn_gap.explain import masks as M
    from relgnn_gap.explain import subgraph as S
    from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model

    out = Path(os.environ["RESULTS"]) / "EXPLAIN_SCREEN" / f"{a.dataset}__{a.task}"
    if (out / "summary.json").exists() and not a.force:
        print(f"[screen] exists: {out}/summary.json")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    L = load_checkpoint_model(a.dataset, a.task,
                              drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()))
    assert L.load_ok, f"checkpoint did not load cleanly: {L.info}"
    ent, tgt = L.task.entity_table, L.task.target_col
    val, test = S.labelled_table(L, "val"), S.labelled_table(L, "test")
    y_val, y_test = val.df[tgt].to_numpy().astype(int), test.df[tgt].to_numpy().astype(int)
    p_val, p_test = S.predict(L, val), S.predict(L, test)
    auroc = float(roc_auc_score(y_test, p_test))
    taus = {k: S.threshold(y_val, p_val, k) for k in ("f1", "balanced")}
    print(f"[screen] {a.dataset}/{a.task}: test AUROC {auroc:.4f}, n_test {len(y_test)}, "
          f"pos rate {y_test.mean():.3f}, taus {taus}", flush=True)

    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(len(y_test), size=min(a.n, len(y_test)), replace=False))
    recs = []
    for r, batch in S.sample_subgraphs(L, test, rows, seed=a.seed):
        n_links = S.n_edges(batch)
        with torch.no_grad():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t = time.time()
            p_full = float(torch.sigmoid(M.logit(L.model, batch, ent)))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec = time.time() - t
            p_nl = C.no_links_prob(L.model, batch, ent) if n_links else p_full
        recs.append({"row": r, "y": int(y_test[r]), "p_full": p_full, "p_nolinks": p_nl,
                     "n_edges": n_links, "n_node_types": len(batch.node_types), "fwd_sec": sec})
    df = pd.DataFrame(recs)
    summ = {"dataset": a.dataset, "task": a.task, "test_auroc": auroc, "n_test": int(len(y_test)),
            "pos_rate_test": float(y_test.mean()), "n_screened": int(len(df)),
            "frac_no_links": float((df.n_edges == 0).mean()),
            "median_edges": float(df.n_edges.median()), "p90_edges": float(df.n_edges.quantile(0.9)),
            "median_fwd_sec": float(df.fwd_sec.median()),
            "mean_p_full": float(df.p_full.mean()), "mean_p_nolinks": float(df.p_nolinks.mean()),
            "info": L.info, "thresholds": {}}
    for name, tau in taus.items():
        yhat_all = (p_test >= tau).astype(int)
        yhat = (df.p_full >= tau).astype(int)
        eff = [C.effect(p, q, int(h)) for p, q, h in zip(df.p_full, df.p_nolinks, yhat)]
        ctx = [C.label(e, n) for e, n in zip(eff, df.n_edges)]
        df[f"yhat_{name}"], df[f"effect_{name}"], df[f"context_{name}"] = yhat, eff, ctx
        df[f"outcome_{name}"] = S.outcome(df.y.to_numpy(), yhat.to_numpy())
        c = pd.Series(ctx)
        summ["thresholds"][name] = {
            "tau": tau,
            "pred_pos_rate_test": float(yhat_all.mean()),
            "outcomes_screened": df[f"outcome_{name}"].value_counts().to_dict(),
            "context_screened": c.value_counts().to_dict(),
            "context_by_pred": {f"yhat={int(k)}": {str(c2): int(v) for c2, v in row.items()}
                                for k, row in df.groupby(f"yhat_{name}")[f"context_{name}"]
                                .value_counts().unstack(fill_value=0).iterrows()},
        }
    summ["seconds"] = time.time() - t0
    df.to_csv(out / "rows.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
