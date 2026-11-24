"""Does an entity's database history support or oppose its prediction?

Compare the prediction on the full computation subgraph with the prediction on the entity's
own row alone (every link removed):

  context_effect = P(yhat | full) - P(yhat | no links)      (yhat = predicted label at tau)
  context        = "supports"  if context_effect >  EPS
                   "opposes"   if context_effect < -EPS
                   "neutral"   otherwise (or no links at all)

GNNExplainer asks which links *produce* the prediction; when the links oppose it (the model's
no-history default already favors yhat and the history argues against it), the best answer
under its objective is to delete them all, and its masks degenerate into a uniform shrink.

Post-hoc for a finished run (reads the stored subgraphs, writes context.csv):
  python -m relgnn_gap.explain.context --dataset rel-f1 --task driver-dnf --dir $RESULTS/EXPLAIN/rel-f1__driver-dnf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from relgnn_gap.explain import masks as M

EPS = 0.01


@torch.no_grad()
def no_links_prob(model, batch, entity: str) -> float:
    none = {et: torch.zeros(batch[et].edge_index.size(1), dtype=torch.bool,
                            device=batch[et].edge_index.device) for et in batch.edge_types}
    return float(torch.sigmoid(M.logit(model, M.keep_edges(batch, none), entity)))


def effect(p_full: float, p_nolinks: float, yhat: int) -> float:
    return (p_full - p_nolinks) if yhat == 1 else (p_nolinks - p_full)


def label(eff: float, n_links: int | float = 1) -> str:
    if not n_links or (isinstance(n_links, float) and np.isnan(n_links)):
        return "neutral"
    return "supports" if eff > EPS else "opposes" if eff < -EPS else "neutral"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)

    from relgnn_gap.explain import subgraph as S
    from relgnn_gap.explain.load import DROP_RELATIONS, load_checkpoint_model

    d = Path(a.dir)
    L = load_checkpoint_model(a.dataset, a.task, drop_relations=DROP_RELATIONS.get((a.dataset, a.task), ()),
                              verbose=False)
    ent = L.task.entity_table
    ents = pd.concat([pd.read_csv(f) for f in sorted(d.glob("entities_s*.csv"))], ignore_index=True)
    p_nl = {}
    for f in sorted(d.glob("masks_s*.pt")):
        for rec in torch.load(f, weights_only=False):
            p_nl[rec["row"]] = no_links_prob(L.model, S.restore(L, rec["meta"]), ent)
    # entities without links were not stored: their prediction already has no links
    ents["p_nolinks"] = [p_nl.get(r, p) for r, p in zip(ents.row, ents.p_full)]
    ents["context_effect"] = [effect(p, q, int(y)) for p, q, y in zip(ents.p_full, ents.p_nolinks, ents.yhat)]
    ents["context"] = [label(e, n) for e, n in zip(ents.context_effect, ents.get("n_links", ents.n_edges_used))]
    out = d / "context.csv"
    ents[["row", "y", "yhat", "outcome", "p_full", "p_nolinks", "context_effect", "context"]].to_csv(out, index=False)
    print(ents.groupby(["context", "outcome"]).size().unstack(fill_value=0).to_string())
    print(json.dumps({"mean_p_full": float(ents.p_full.mean()), "mean_p_nolinks": float(ents.p_nolinks.mean())}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
