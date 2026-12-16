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
Used by explain.run (p_nolinks, context per row) and explain.screen.
"""

from __future__ import annotations

import numpy as np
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
