"""The four paper tasks and the authors' per-task RelGNN configs.

`AUTHOR_CONFIGS` is copied verbatim from snap-stanford/RelGNN@cffdb8b
`examples/utils.py:get_configs` (model_config, loader_config). The authors did not
release lr / epochs / steps, so C1 keeps RelArena's lr default (0.005) and its fixed
10 epochs x 2000 steps; RelArena also fixes batch size at 512.
"""

from __future__ import annotations

TASKS: list[tuple[str, str]] = [
    ("rel-f1", "driver-dnf"),
    ("rel-f1", "driver-top3"),
    ("rel-stack", "user-badge"),
    ("rel-stack", "user-engagement"),
]

# Tasks used in the explanation experiments (Tables 2 and 5).
EXPLAIN_TASKS: list[tuple[str, str]] = [
    ("rel-f1", "driver-dnf"),
    ("rel-f1", "driver-top3"),
    ("rel-stack", "user-engagement"),
]

AUTHOR_CONFIGS: dict[tuple[str, str], tuple[dict, dict]] = {
    ("rel-f1", "driver-dnf"): (
        {"num_model_layers": 2, "channels": 128, "aggr": "sum", "num_heads": 1},
        {"batch_size": 256, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "directional"},
    ),
    ("rel-f1", "driver-top3"): (
        {"num_model_layers": 1, "channels": 128, "aggr": "sum", "num_heads": 2, "simplified_MP": True},
        {"batch_size": 256, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "directional"},
    ),
    ("rel-stack", "user-badge"): (
        {"num_model_layers": 4, "channels": 128, "aggr": "sum", "num_heads": 16},
        {"batch_size": 2048, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "directional"},
    ),
    ("rel-stack", "user-engagement"): (
        {"num_model_layers": 4, "channels": 128, "aggr": "sum", "num_heads": 8},
        {"batch_size": 1024, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "directional"},
    ),
}

RELARENA_DEFAULT_LR = 0.005


def relarena_config(dataset: str, task: str) -> dict:
    """Authors' config as a RelArena relgnn-es config dict (run C1)."""
    model_cfg, loader_cfg = author_config(dataset, task)
    assert loader_cfg["num_layers"] == 2, "RelArena fixes sampling depth at 2"
    return {
        "channels": model_cfg["channels"],
        "num_model_layers": model_cfg["num_model_layers"],
        "num_heads": model_cfg["num_heads"],
        "aggr": model_cfg["aggr"],
        "num_neighbors": loader_cfg["num_neighbors"],
        "subgraph_type": loader_cfg["subgraph_type"],
        "simplified_MP": bool(model_cfg.get("simplified_MP", False)),
        "lr": RELARENA_DEFAULT_LR,
    }


def author_config(dataset: str, task: str) -> tuple[dict, dict]:
    """(model_cfg, loader_cfg): AUTHOR_CONFIGS, else the authors' get_configs read from
    the cloned snap-stanford/RelGNN repo (third_party/RelGNN/examples/utils.py)."""
    if (dataset, task) in AUTHOR_CONFIGS:
        return AUTHOR_CONFIGS[(dataset, task)]
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "third_party/RelGNN/examples/utils.py"
    spec = importlib.util.spec_from_file_location("_relgnn_upstream_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.get_configs(dataset, task)
    if cfg is None:
        raise KeyError(f"no RelGNN config for {dataset}/{task}")
    return cfg
