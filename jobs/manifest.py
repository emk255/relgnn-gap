"""Write a job manifest: one line per array task, "<env> <command...>".

Phases:
  f1        the F1 milestone (driver-dnf): B_rb1, B_rb2, B', C1 s0, D s0
  full      every run for every task (B*, B', C1/C2 x3 seeds, D shards s0-4)
  refit     E refits: needs D shards done; picks best inner-val config of 5 shards
            (default + 50 sampled) per task and refits it for seeds 0-2

python jobs/manifest.py f1 > jobs/manifests/f1.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from relgnn_gap.configs import TASKS  # noqa: E402

M = "python -m relgnn_gap"


def checkpoint_lines(ds: str, tk: str) -> list[str]:
    return [
        f"official_rb1 {M}.official_eval --dataset {ds} --task {tk} --label rb1",
        f"official_rb2 {M}.official_eval --dataset {ds} --task {tk} --label rb2",
        f"relarena {M}.eval_checkpoint --dataset {ds} --task {tk}",
    ]


def run_line(variant: str, ds: str, tk: str, seed: int, extra: str = "") -> str:
    return f"relarena {M}.run --variant {variant} --dataset {ds} --task {tk} --seed {seed} {extra}".strip()


def phase_f1() -> list[str]:
    ds, tk = "rel-f1", "driver-dnf"
    return checkpoint_lines(ds, tk) + [run_line("C1", ds, tk, 0), run_line("D", ds, tk, 0)]


def phase_full() -> list[str]:
    lines = []
    for ds, tk in TASKS:
        lines += checkpoint_lines(ds, tk)
        for s in range(3):
            lines += [run_line("C1", ds, tk, s), run_line("C2", ds, tk, s)]
        lines += [run_line("D", ds, tk, s) for s in range(5)]  # D = s0-2; E pools s0-4
    # user-badge: inner-val ~0.89 for every config but test ~0.61 -> per-epoch log of
    # loss / val score / prediction distribution in both inner and outer phases.
    lines.append(run_line("DIAG", "rel-stack", "user-badge", 0))
    return lines


F1_PIN = "/scratch/kim_elliot_neu/relgnn_gap/bprime_graph/rel-f1__driver-dnf/stypes.json"


def grid_tag(st: str, bs: int, lr: float, ep: int) -> str:
    return f"g_st{st}_bs{bs}_lr{lr:g}_ep{ep}"


def phase_f1grid() -> list[str]:
    """Training-recipe isolation on rel-f1/driver-dnf with the authors' model config.

    Factors: column types (R = RelArena's cached random draw, P = pinned to the
    checkpoint's), batch size, lr, epochs. 16 cells x seeds 0-2, one job per cell.
    Plus B' under 5 neighbor-sampling seeds.
    """
    from relgnn_gap.configs import relarena_config

    ds, tk = "rel-f1", "driver-dnf"
    lines = [f"relarena {M}.eval_checkpoint --dataset {ds} --task {tk} --force "
             "--sample-seeds 42,0,1,2,3"]
    for st in ["R", "P"]:
        for bs in [512, 256]:
            for lr in [0.005, 0.001]:
                for ep in [10, 40]:
                    cfg = relarena_config(ds, tk, with_batch_size=False)
                    cfg.update(batch_size=bs, lr=lr, epochs=ep)
                    if st == "P":
                        cfg["pin_stypes"] = F1_PIN
                    cfg_json = json.dumps(cfg, separators=(",", ":"))
                    lines.append(run_line(
                        "FIXED", ds, tk, 0,
                        f"--seeds 0,1,2 --patched --diag --tag {grid_tag(st, bs, lr, ep)} "
                        f"--config-json '{cfg_json}'"))
    return lines


def phase_refit(results: Path) -> list[str]:
    import pandas as pd

    lines = []
    for ds, tk in TASKS:
        files = [results / "D" / f"{ds}__{tk}" / f"seed{s}.csv" for s in range(5)]
        missing = [f for f in files if not f.exists()]
        if missing:
            print(f"# {ds}/{tk}: waiting on {len(missing)} shard(s)", file=sys.stderr)
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df[df["error"].isna()] if "error" in df else df
        best = df.loc[df["val_score"].idxmax()]  # all focus tasks are AUROC (higher better)
        cfg = json.loads(best["config"]) if isinstance(best["config"], str) else best["config"]
        cfg_json = json.dumps(cfg, separators=(",", ":"))
        for s in range(3):
            lines.append(run_line("FIXED", ds, tk, s, f"--tag E50 --config-json '{cfg_json}'"))
    return lines


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "f1":
        out = phase_f1()
    elif phase == "f1grid":
        out = phase_f1grid()
    elif phase == "full":
        out = phase_full()
    elif phase == "refit":
        out = phase_refit(Path(sys.argv[2]))
    else:
        raise SystemExit(f"unknown phase {phase}")
    print("\n".join(out))
