"""GraphFramEx metrics (Amara et al., "GraphFramEx: Towards Systematic Evaluation of
Explainability Methods for Graph Neural Networks", arXiv 2206.09677), reimplemented for a
binary relational task.

Per explained entity we store raw probabilities: p_full (whole computation subgraph), p_S
(explanation subgraph only) and p_out (subgraph with the explanation removed), for each
explainer x mask transformation x mask nature. Everything below is computed from those.

  phenomenon focus (target = true label y), accuracy version:
    fid+ = |1[yhat = y] - 1[yhat(G\\S) = y]|,  fid- = |1[yhat = y] - 1[yhat(G_S) = y]|
  model focus (target = predicted label yhat):
    fid+ = 1 - 1[yhat(G\\S) = yhat],  fid- = 1 - 1[yhat(G_S) = yhat]
  probability versions: |P(target | G) - P(target | G')| with G' = G\\S (fid+) or G_S (fid-)
    (the paper's phenomenon-focus probability version is signed; GraphFramEx's code takes
    the absolute value; we keep both: *_prob is absolute, *_prob_signed is signed)
  characterization = (w+ + w-) / (w+/fid+ + w-/(1 - fid-)), w+ = w- = 0.5 by default
    (the weighted harmonic mean of fid+ and 1 - fid-; computed on the averaged fidelities).
Predicted labels use the threshold tau (F1-optimal on outer val), since positives are rare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def target_prob(p: np.ndarray, target: np.ndarray) -> np.ndarray:
    """P(target class) from P(class 1)."""
    return np.where(target == 1, p, 1.0 - p)


def per_entity_fidelity(p_full, p_S, p_out, y, tau: float) -> pd.DataFrame:
    p_full, p_S, p_out, y = map(np.asarray, (p_full, p_S, p_out, y))
    yh, yh_S, yh_out = (p_full >= tau).astype(int), (p_S >= tau).astype(int), (p_out >= tau).astype(int)
    d = {}
    # phenomenon focus
    d["phen_fid+_acc"] = np.abs((yh == y).astype(int) - (yh_out == y).astype(int))
    d["phen_fid-_acc"] = np.abs((yh == y).astype(int) - (yh_S == y).astype(int))
    d["phen_fid+_prob_signed"] = target_prob(p_full, y) - target_prob(p_out, y)
    d["phen_fid-_prob_signed"] = target_prob(p_full, y) - target_prob(p_S, y)
    d["phen_fid+_prob"] = np.abs(d["phen_fid+_prob_signed"])
    d["phen_fid-_prob"] = np.abs(d["phen_fid-_prob_signed"])
    # model focus
    d["model_fid+_acc"] = 1 - (yh_out == yh).astype(int)
    d["model_fid-_acc"] = 1 - (yh_S == yh).astype(int)
    d["model_fid+_prob"] = np.abs(target_prob(p_full, yh) - target_prob(p_out, yh))
    d["model_fid-_prob"] = np.abs(target_prob(p_full, yh) - target_prob(p_S, yh))
    return pd.DataFrame(d)


def characterization(fid_plus: float, fid_minus: float, w_plus: float = 0.5, w_minus: float = 0.5) -> float:
    a, b = float(fid_plus), 1.0 - float(fid_minus)
    if a <= 0 or b <= 0:
        return 0.0
    return (w_plus + w_minus) / (w_plus / a + w_minus / b)


def summarize(df: pd.DataFrame, group_cols: list[str], w_plus: float = 0.5) -> pd.DataFrame:
    """Mean fidelities and characterization scores per group of per-entity rows."""
    fid_cols = [c for c in df.columns if "_fid" in c]
    g = df.groupby(group_cols)[fid_cols].mean()
    for focus in ("phen", "model"):
        for kind in ("acc", "prob"):
            g[f"{focus}_charact_{kind}"] = [
                characterization(r[f"{focus}_fid+_{kind}"], r[f"{focus}_fid-_{kind}"], w_plus, 1 - w_plus)
                for _, r in g.iterrows()
            ]
    g["n"] = df.groupby(group_cols).size()
    return g.reset_index()


def _selftest() -> None:
    # equal weights reduce to the harmonic mean 2 a b / (a + b), a = fid+, b = 1 - fid-
    for fp, fm in [(0.8, 0.1), (0.3, 0.5), (1.0, 0.0)]:
        a, b = fp, 1 - fm
        assert abs(characterization(fp, fm) - 2 * a * b / (a + b)) < 1e-12
    assert characterization(0.0, 0.2) == 0.0
    # toy entities: tau 0.5; entity 0 flips when S is removed and keeps its label on S alone
    f = per_entity_fidelity([0.9, 0.2], [0.8, 0.3], [0.3, 0.1], [1, 0], 0.5)
    assert list(f["model_fid+_acc"]) == [1, 0] and list(f["model_fid-_acc"]) == [0, 0]
    assert np.allclose(f["model_fid+_prob"], [0.6, 0.1]) and np.allclose(f["model_fid-_prob"], [0.1, 0.1])
    assert list(f["phen_fid+_acc"]) == [1, 0]
    print("metrics selftest ok")


if __name__ == "__main__":
    _selftest()
