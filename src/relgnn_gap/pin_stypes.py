"""Recover the column types (stypes) a released RelGNN checkpoint was trained with.

relbench's `get_stype_proposal` infers each column's stype from an *unseeded* random
1,000-row sample, so columns near torch_frame's categorical threshold flip between
numerical and categorical across builds. A checkpoint only loads, and its weights only
line up, under the draw the authors happened to get. The checkpoint's encoder buffers
record that draw:

  encoder.encoders.<table>.encoder.encoder_dict.numerical.mean        one entry per numerical col, in order
  encoder.encoders.<table>.encoder.encoder_dict.categorical.offset    one per categorical col
  encoder.encoders.<table>.encoder.encoder_dict.embedding.biases      one row per text_embedded col
  encoder.encoders.<table>.encoder.encoder_dict.timestamp.min_year    one per timestamp col
  encoder.encoders.<table>.encoder.encoder_dict.multicategorical.offset

Procedure: draw the proposal many times with fixed numpy seeds to find which columns are
ambiguous. Then, per table, search the assignments of the ambiguous columns for the one
whose per-group column counts match the checkpoint and whose numerical means (computed on
the DB the graph is built from, same order) equal the checkpoint's stored means.

Works in both relbench 1.1.0 (official envs, py3.10) and 2.1.2 (relarena env).
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_GROUP = {"text_embedded": "embedding"}  # stype value -> tensor-frame encoder group
_COUNT_KEY = {
    "numerical": "mean",
    "categorical": "offset",
    "multicategorical": "offset",
    "embedding": "biases",
    "timestamp": "min_year",
}


def _prefix(table: str, group: str) -> str:
    return f"encoder.encoders.{table}.encoder.encoder_dict.{group}."


def ckpt_signature(state: dict, table: str) -> dict[str, Any]:
    """Per-group column counts (and numerical means) stored in the checkpoint."""
    sig: dict[str, Any] = {}
    for group, key in _COUNT_KEY.items():
        t = state.get(_prefix(table, group) + key)
        if t is not None:
            sig[group] = int(t.shape[0])
    mean = state.get(_prefix(table, "numerical") + "mean")
    sig["numerical_mean"] = None if mean is None else [float(x) for x in mean]
    return sig


def _feature_cols(table) -> set[str]:
    drop = set(table.fkey_col_to_pkey_table)
    if table.pkey_col is not None:
        drop.add(table.pkey_col)
    return set(table.df.columns) - drop


def candidate_stypes(db, n_draws: int = 64) -> dict[str, dict[str, list[str]]]:
    """Every stype each column takes over `n_draws` seeded proposals (most common first)."""
    from relbench.modeling.utils import get_stype_proposal

    seen: dict[str, dict[str, Counter]] = {}
    order: dict[str, list[str]] = {}
    for seed in range(n_draws):
        np.random.seed(seed)  # pandas .sample() uses numpy's global RNG
        prop = get_stype_proposal(db)
        for t, cols in prop.items():
            order.setdefault(t, list(cols))
            for c, s in cols.items():
                seen.setdefault(t, {}).setdefault(c, Counter())[s.value] += 1
    return {t: {c: [s for s, _ in seen[t][c].most_common()] for c in order[t]} for t in order}


def _numerical_means(df, cols: list[str]) -> list[float]:
    out = []
    for c in cols:
        x = np.asarray(df[c], dtype=float)
        x = x[np.isfinite(x)]
        out.append(float(x.mean()) if x.size else float("nan"))
    return out


def pin(db, state: dict, n_draws: int = 64, rtol: float = 1e-4) -> tuple[dict, dict]:
    """Return (pinned stypes {table: {col: stype value}}, report)."""
    cands = candidate_stypes(db, n_draws)
    pinned: dict[str, dict[str, str]] = {}
    report: dict[str, Any] = {"n_draws": n_draws, "tables": {}}
    for t, cols in cands.items():
        table = db.table_dict[t]
        feats = _feature_cols(table)
        amb = [c for c in cols if c in feats and len(cols[c]) > 1]
        sig = ckpt_signature(state, t)
        rep: dict[str, Any] = {"ambiguous": {c: cols[c] for c in amb}, "ckpt": sig}
        if not any(k in sig for k in _COUNT_KEY):
            # Table has no encoder in the checkpoint (e.g. no feature columns): keep the modal draw.
            pinned[t] = {c: v[0] for c, v in cols.items()}
            rep["status"] = "no-encoder-in-ckpt"
            report["tables"][t] = rep
            continue
        matches = []
        for combo in itertools.product(*[cols[c] for c in amb]) if amb else [()]:
            assign = {c: cols[c][0] for c in cols}
            assign.update(dict(zip(amb, combo)))
            counts = Counter(_GROUP.get(assign[c], assign[c]) for c in cols if c in feats)
            if any(counts.get(g, 0) != sig.get(g, 0) for g in _COUNT_KEY):
                continue
            # torch_frame orders columns by name within each stype group (checkpoint
            # buffers are [alt, lat, lng] for circuits, df order is lat, lng, alt).
            num_cols = sorted(c for c in cols if c in feats and assign[c] == "numerical")
            if sig["numerical_mean"] is not None:
                ours = _numerical_means(table.df, num_cols)
                if not np.allclose(ours, sig["numerical_mean"], rtol=rtol, atol=1e-6, equal_nan=True):
                    continue
            matches.append(assign)
        if not matches:
            rep["status"] = "NO-MATCH"
            report["tables"][t] = rep
            raise ValueError(f"no stype assignment for table {t!r} matches the checkpoint: "
                             + json.dumps(rep, default=str))
        rep["status"] = "unique" if len(matches) == 1 else f"{len(matches)}-way-tie(first-taken)"
        rep["changed_vs_modal"] = {c: matches[0][c] for c in cols if matches[0][c] != cols[c][0]}
        pinned[t] = matches[0]
        report["tables"][t] = rep
    return pinned, report


def to_stype_dict(pinned: dict[str, dict[str, str]]):
    from torch_frame import stype

    return {t: {c: stype(s) for c, s in cols.items()} for t, cols in pinned.items()}


def pin_for_checkpoint(dataset: str, task: str, db, out_json: Path | None = None) -> tuple[dict, dict]:
    """Download the HF checkpoint for (dataset, task) and pin stypes against `db`."""
    import torch
    from huggingface_hub import hf_hub_download

    ckpt = hf_hub_download(repo_id="tianlangchen/RelGNN", filename=f"{dataset}_{task}.pth")
    state = torch.load(ckpt, map_location="cpu")
    pinned, report = pin(db, state)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(pinned, indent=2))
        out_json.with_suffix(".report.json").write_text(json.dumps(report, indent=2, default=str))
    return pinned, report


def summarize(report: dict) -> str:
    lines = []
    for t, r in report["tables"].items():
        ch = r.get("changed_vs_modal") or {}
        lines.append(f"  {t:24s} {r['status']:18s} ambiguous={list(r['ambiguous'])} "
                     f"changed_vs_modal={ch}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from relbench.datasets import get_dataset

    db = get_dataset(a.dataset, download=True).get_db()  # censored at test_timestamp, like the scripts
    _, rep = pin_for_checkpoint(a.dataset, a.task, db, a.out)
    print(summarize(rep))
    print(f"wrote {a.out}")
