"""Focus tasks, self-reported RelGNN numbers (run A), and the authors' per-task configs.

`AUTHOR_CONFIGS` is copied verbatim from snap-stanford/RelGNN@cffdb8b
`examples/utils.py:get_configs` (model_config + loader_config). The authors never
released lr / epochs / steps, so C-runs keep RelArena's lr default (0.005) and its
fixed 10 epochs x 2000 steps.
"""

from __future__ import annotations

TASKS: list[tuple[str, str]] = [
    ("rel-f1", "driver-dnf"),
    ("rel-f1", "driver-top3"),
    ("rel-stack", "user-badge"),
    ("rel-amazon", "item-churn"),
    ("rel-trial", "study-outcome"),
]

# Run A: relgnn_MR rows of relarena/baseline_results/reference_results.csv (AUROC).
PAPER = {
    ("rel-f1", "driver-dnf"): 0.7529,
    ("rel-f1", "driver-top3"): 0.8569,
    ("rel-stack", "user-badge"): 0.8898,
    ("rel-amazon", "item-churn"): 0.8264,
    ("rel-trial", "study-outcome"): 0.7124,
}

# RelArena relgnn-es seed-0 checked-in result (tuned, default) for the D sanity check.
RELARENA_SEED0 = {
    ("rel-f1", "driver-dnf"): (0.7261, 0.7035),
    ("rel-f1", "driver-top3"): (0.7589, 0.7350),
    ("rel-stack", "user-badge"): (0.6206, 0.6041),
    ("rel-amazon", "item-churn"): (0.7856, 0.7746),
    ("rel-trial", "study-outcome"): (0.6574, 0.6734),
}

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
    ("rel-amazon", "item-churn"): (
        {"num_model_layers": 4, "channels": 256, "aggr": "sum", "num_heads": 16},
        {"batch_size": 2048, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "directional"},
    ),
    ("rel-trial", "study-outcome"): (
        {"num_model_layers": 2, "channels": 256, "aggr": "sum", "num_heads": 1},
        {"batch_size": 512, "num_neighbors": 128, "num_layers": 2, "subgraph_type": "bidirectional"},
    ),
}

RELARENA_DEFAULT_LR = 0.005


def relarena_config(dataset: str, task: str, *, with_batch_size: bool) -> dict:
    """Authors' config expressed as a RelArena relgnn config dict.

    with_batch_size=False -> C1 (stock relgnn-es, batch fixed at 512);
    with_batch_size=True  -> C2 (relgnn-es-patched honours `batch_size`).
    """
    model_cfg, loader_cfg = AUTHOR_CONFIGS[(dataset, task)]
    assert loader_cfg["num_layers"] == 2, "RelArena fixes sampling depth at 2"
    cfg = {
        "channels": model_cfg["channels"],
        "num_model_layers": model_cfg["num_model_layers"],
        "num_heads": model_cfg["num_heads"],
        "aggr": model_cfg["aggr"],
        "num_neighbors": loader_cfg["num_neighbors"],
        "subgraph_type": loader_cfg["subgraph_type"],
        "simplified_MP": bool(model_cfg.get("simplified_MP", False)),
        "lr": RELARENA_DEFAULT_LR,
    }
    if with_batch_size:
        cfg["batch_size"] = loader_cfg["batch_size"]
    return cfg


def author_config(dataset: str, task: str) -> tuple[dict, dict]:
    """(model_cfg, loader_cfg) for any task: AUTHOR_CONFIGS, else the authors' get_configs
    read straight from the vendored snap-stanford/RelGNN repo (examples/utils.py)."""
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
