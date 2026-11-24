"""How often does each column's stype flip between RelGNN graph builds?

RelArena's RelGNN graph (relarena.models.relgnn.preprocessing._materialize) calls
relbench's unseeded `get_stype_proposal` once per cached graph, and the inner (tuning) and
outer (final fit + test) graphs are separate caches. So each phase freezes an independent
random draw. This script, for one dataset/task:

  1. draws the proposal `--n-draws` times (fixed numpy seeds) on the inner and on the outer
     censored DB, and reports every feature column whose stype is not constant;
  2. estimates P(inner draw != outer draw) for two independent draws, i.e. how often a
     config tuned on one encoding is refit and tested on another;
  3. records the seeded proposal RelArena's shared GNN code uses (`propose_stypes`, seed 0,
     what GraphSAGE gets) on both phases;
  4. pins the released checkpoint's draw (authors' encoding) on the outer DB.

Writes $RESULTS/stypes/<ds>__<task>/flips.json and prints a summary.

  python -m relgnn_gap.stype_flips --dataset rel-stack --task user-badge --n-draws 200
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np


def draws(db, n: int) -> list[dict[str, dict[str, str]]]:
    from relbench.modeling.utils import get_stype_proposal

    out = []
    for seed in range(n):
        np.random.seed(seed)  # pandas .sample() uses numpy's global RNG
        out.append({t: {c: s.value for c, s in cols.items()}
                    for t, cols in get_stype_proposal(db).items()})
    return out


def feature_cols(db) -> dict[str, set[str]]:
    from relgnn_gap.pin_stypes import _feature_cols

    return {t: _feature_cols(tab) for t, tab in db.table_dict.items()}


def signature(d: dict, feats: dict[str, set[str]]) -> str:
    return json.dumps({t: {c: s for c, s in sorted(cols.items()) if c in feats[t]}
                       for t, cols in sorted(d.items())}, sort_keys=True)


def column_stats(ds: list[dict], feats) -> dict[str, dict[str, dict[str, int]]]:
    acc: dict[str, dict[str, Counter]] = {}
    for d in ds:
        for t, cols in d.items():
            for c, s in cols.items():
                if c in feats[t]:
                    acc.setdefault(t, {}).setdefault(c, Counter())[s] += 1
    return {t: {c: dict(cnt.most_common()) for c, cnt in cols.items() if len(cnt) > 1}
            for t, cols in acc.items() if any(len(cnt) > 1 for cnt in cols.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--out-root", default=os.environ.get("RESULTS", "results_local"))
    ap.add_argument("--no-pin", action="store_true")
    a = ap.parse_args(argv)

    from relarena.dataset import RelBenchDatasetTask
    from relarena.models._shared.gnn._vendor.graph import propose_stypes

    t0 = time.time()
    source = RelBenchDatasetTask(a.dataset, a.task, download=True)
    phases = {"inner": source.inner_split().db_state, "outer": source.outer_split().db_state}
    print(f"loaded splits in {time.time() - t0:.0f}s", flush=True)

    res: dict = {"dataset": a.dataset, "task": a.task, "n_draws": a.n_draws, "phases": {}}
    sigs = {}
    for ph, db in phases.items():
        feats = feature_cols(db)
        t1 = time.time()
        ds = draws(db, a.n_draws)
        sig = Counter(signature(d, feats) for d in ds)
        sigs[ph] = sig
        seeded = {t: {c: s.value for c, s in cols.items()} for t, cols in propose_stypes(db).items()}
        res["phases"][ph] = {
            "n_rows": {t: len(tab.df) for t, tab in db.table_dict.items()},
            "flipping_columns": column_stats(ds, feats),
            "n_distinct_encodings": len(sig),
            "modal_encoding_share": sig.most_common(1)[0][1] / a.n_draws,
            "relarena_seeded_proposal": seeded,
            "seconds": time.time() - t1,
        }
        print(f"[{ph}] {a.n_draws} draws in {time.time() - t1:.0f}s; "
              f"{len(sig)} distinct encodings; modal share {res['phases'][ph]['modal_encoding_share']:.2f}",
              flush=True)
        for t, cols in res["phases"][ph]["flipping_columns"].items():
            for c, cnt in cols.items():
                print(f"   {t}.{c}: {cnt}")

    # Two independent draws (inner cache, outer cache): P(same encoding).
    pi = {k: v / a.n_draws for k, v in sigs["inner"].items()}
    po = {k: v / a.n_draws for k, v in sigs["outer"].items()}
    p_same = sum(pi[k] * po.get(k, 0.0) for k in pi)
    res["p_inner_outer_differ"] = 1 - p_same
    print(f"P(inner and outer graphs encode some feature column differently) = {1 - p_same:.3f}")

    if not a.no_pin:
        from relgnn_gap.pin_stypes import pin_for_checkpoint, summarize

        out_pin = Path(os.environ.get("SCR", ".")) / "bprime_graph" / f"{a.dataset}__{a.task}" / "stypes.json"
        try:
            pinned, report = pin_for_checkpoint(a.dataset, a.task, phases["outer"], out_pin)
            print("authors' (checkpoint) encoding on outer DB:\n" + summarize(report))
            feats = feature_cols(phases["outer"])
            ps = signature(pinned, feats)
            res["authors_encoding_share_outer"] = sigs["outer"].get(ps, 0) / a.n_draws
            res["authors_encoding_share_inner"] = sigs["inner"].get(ps, 0) / a.n_draws
            res["authors_encoding"] = pinned
            res["pin_report"] = report
            print(f"share of random draws equal to the authors' encoding: "
                  f"inner {res['authors_encoding_share_inner']:.2f}, outer {res['authors_encoding_share_outer']:.2f}")
        except Exception as e:  # a NO-MATCH is itself a finding
            res["pin_error"] = repr(e)[:4000]
            print(f"pin failed: {e!r}"[:2000])

    out = Path(a.out_root) / "stypes" / f"{a.dataset}__{a.task}" / "flips.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {out} ({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
