"""`relgnn-es-patched`: RelArena's relgnn-es with optional recipe knobs, nothing else changed.

Optional config keys (absent -> RelArena's stock value):
  batch_size            int   (stock: 512)
  epochs                int   (stock: 10)
  max_steps_per_epoch   int   (stock: 2000)
  pin_stypes            str   path to a {table: {col: stype}} JSON (see pin_stypes.py).
                              The graph is then built with those column types instead of
                              RelArena's cached graph, whose types come from one random draw.
If RELGNN_GAP_DIAG is set to a path, one JSON line per epoch is appended with the mean
train loss and the prediction mean/std of every inference pass (val each epoch, then test).

All of this works by temporarily rebinding module globals of `relarena.models.relgnn.model`
(`_BATCH_SIZE`, `_EPOCHS`, `_MAX_STEPS_PER_EPOCH`, `train_epoch`, `infer`, `load_graph`)
around the stock `fit`/`predict`, so the training loop itself is RelArena's code verbatim.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import relarena.models.relgnn.model as _rm
from relarena.models.relgnn.model import RELGNN_SPACE, RelGNNEarlyStopModel
from relarena_core.registry import register_model, registry

_STOCK = {
    "_BATCH_SIZE": _rm._BATCH_SIZE,
    "_EPOCHS": _rm._EPOCHS,
    "_MAX_STEPS_PER_EPOCH": _rm._MAX_STEPS_PER_EPOCH,
}
_STOCK_INFER = _rm.infer
_STOCK_LOAD_GRAPH = _rm.load_graph
_STOCK_MAKE_LOADER = _rm._make_loader
_STOCK_PRIMARY_METRIC = _rm.primary_metric

# In-process memo of pinned graphs: (pin path, phase, max timestamp) -> (data, col_stats).
_PINNED_GRAPHS: dict[tuple, Any] = {}


def _pinned_load_graph(pin_path: str):
    """A drop-in for relarena's load_graph that materializes with pinned column types.

    Same call as relarena.models.relgnn.preprocessing._materialize, except the column
    types. Cached on disk per (pin file, phase) under $SCR/pinned_graph.
    """
    from relbench.modeling.graph import make_pkey_fkey_graph
    from torch_frame.config.text_embedder import TextEmbedderConfig

    from relarena.models._shared.gnn._vendor.gnn import GloveTextEmbedding
    from relarena.models.relgnn.preprocessing import _TEXT_EMBED_BATCH_SIZE

    from relgnn_gap.pin_stypes import to_stype_dict

    pinned = to_stype_dict(json.loads(Path(pin_path).read_text()))

    def load_graph(db, cache, run_identity):
        phase = getattr(run_identity, "phase", None) or "direct"
        key = (pin_path, phase, str(db.max_timestamp))
        if key not in _PINNED_GRAPHS:
            tag = Path(pin_path).parent.name
            cache_dir = Path(os.environ["SCR"]) / "pinned_graph" / tag / phase
            _PINNED_GRAPHS[key] = make_pkey_fkey_graph(
                db,
                col_to_stype_dict={t: dict(c) for t, c in pinned.items()},
                text_embedder_cfg=TextEmbedderConfig(
                    text_embedder=GloveTextEmbedding(device="cpu"),
                    batch_size=_TEXT_EMBED_BATCH_SIZE,
                ),
                cache_dir=str(cache_dir),
            )
        return _PINNED_GRAPHS[key]

    return load_graph


class _Diag:
    def __init__(self, path: str, phase: str | None):
        self.path, self.phase = path, phase
        self.epoch = 0
        self.in_fit = False
        self.loader_args = None
        self.test_loader = None
        self.test_y = None

    def write(self, **rec: Any) -> None:
        rec.update(phase=self.phase, time=time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")


def _logging_train_epoch(diag: _Diag):
    def train_epoch(model, loader, optimizer, loss_fn, task, device, max_steps):
        # Same as relarena.models._shared.gnn.training.train_epoch, plus loss capture.
        model.train()
        entity = task.entity_table
        losses = []
        for steps, batch in enumerate(loader):
            if steps >= max_steps:
                break
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch, entity).view(-1)
            loss = loss_fn(pred.float(), batch[entity].y.float())
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        diag.epoch += 1
        diag.write(kind="train", epoch=diag.epoch, steps=len(losses),
                   train_loss=float(np.mean(losses)) if losses else None)

    return train_epoch


def _logging_infer(diag: _Diag):
    def infer(model, loader, task, device, clamp):
        pred = _STOCK_INFER(model, loader, task, device, clamp)
        diag.write(kind="infer", epoch=diag.epoch, n=int(pred.shape[0]),
                   pred_mean=float(np.mean(pred)), pred_std=float(np.std(pred)))
        # Outer phase only, during fit (the val pass after each epoch): also score the
        # labelled test table with the current weights. Diagnostic only: it never feeds
        # back into training or checkpoint selection.
        if (os.environ.get("RELGNN_GAP_DIAG_TEST") and diag.phase == "outer"
                and diag.in_fit and diag.loader_args is not None):
            from sklearn.metrics import roc_auc_score

            if diag.test_loader is None:
                test = task.get_table("test", mask_input_cols=False)
                data, kw = diag.loader_args
                diag.test_y = test.df[task.target_col].to_numpy()
                diag.test_loader = _STOCK_MAKE_LOADER(data, test, task, **dict(kw, shuffle=False))
            tp = _STOCK_INFER(model, diag.test_loader, task, device, clamp)
            diag.write(kind="test_probe", epoch=diag.epoch, n=int(tp.shape[0]),
                       test_auroc=float(roc_auc_score(diag.test_y, tp)),
                       pred_mean=float(np.mean(tp)), pred_std=float(np.std(tp)))
        return pred

    return infer


def _logging_primary_metric(diag: _Diag):
    def primary_metric(task):
        fn = _STOCK_PRIMARY_METRIC(task)

        def metric(y_true, y_pred):
            s = fn(y_true, y_pred)
            diag.write(kind="val_score", epoch=diag.epoch, score=float(s))
            return s

        metric.__name__ = getattr(fn, "__name__", "metric")
        return metric

    return primary_metric


def _recording_make_loader(diag: _Diag):
    def make_loader(data, table, task, **kw):
        if kw.get("shuffle"):  # the train loader: remember how loaders are built
            diag.loader_args = (data, kw)
        return _STOCK_MAKE_LOADER(data, table, task, **kw)

    return make_loader


@contextlib.contextmanager
def _patched(config: dict, diag: _Diag | None):
    names = list(_STOCK) + ["train_epoch", "infer", "load_graph", "_make_loader", "primary_metric"]
    saved = {n: getattr(_rm, n) for n in names}
    _rm._BATCH_SIZE = int(config.get("batch_size", _STOCK["_BATCH_SIZE"]))
    _rm._EPOCHS = int(config.get("epochs", _STOCK["_EPOCHS"]))
    _rm._MAX_STEPS_PER_EPOCH = int(config.get("max_steps_per_epoch", _STOCK["_MAX_STEPS_PER_EPOCH"]))
    if config.get("pin_stypes"):
        _rm.load_graph = _pinned_load_graph(str(config["pin_stypes"]))
    if diag is not None:
        _rm.train_epoch = _logging_train_epoch(diag)
        _rm.infer = _logging_infer(diag)
        _rm.primary_metric = _logging_primary_metric(diag)
        _rm._make_loader = _recording_make_loader(diag)
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(_rm, n, v)


class RelGNNEarlyStopPatchedModel(RelGNNEarlyStopModel):
    name = "relgnn-es-patched"

    def _diag(self) -> _Diag | None:
        path = os.environ.get("RELGNN_GAP_DIAG")
        if not path:
            return None
        d = _Diag(path, getattr(self.run_identity, "phase", None))
        d.write(kind="start", config=dict(self.config),
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        return d

    def fit(self, task, db, train_table, val_table, *, seed, time_limit=None):
        self._diag_obj = self._diag()
        with _patched(dict(self.config), self._diag_obj):
            if self._diag_obj is not None:
                self._diag_obj.in_fit = True
            try:
                return super().fit(task, db, train_table, val_table, seed=seed, time_limit=time_limit)
            finally:
                if self._diag_obj is not None:
                    self._diag_obj.in_fit = False

    def predict(self, task, db, table):
        with _patched(dict(self.config), getattr(self, "_diag_obj", None)):
            return super().predict(task, db, table)


if "relgnn-es-patched" not in registry:
    register_model(search_space=RELGNN_SPACE)(RelGNNEarlyStopPatchedModel)
