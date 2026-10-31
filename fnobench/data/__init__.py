"""Dataset registry.

Every dataset module exposes `load(work_dir, quick, data_seed, log) -> Dataset`.
To add a dataset, copy `_template.py`, fill it in, and add one line to DATASETS below.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


@dataclass
class Dataset:
    name: str
    task: str                       # "field" (accuracy = relative L2 vs a tolerance) or "crack" (decision metrics)
    weights_name: str               # base name of the weights file, e.g. "fno_darcy" -> fno_darcy.pt
    X_train: torch.Tensor
    Y_train: torch.Tensor
    X_test: torch.Tensor
    Y_test: torch.Tensor
    model_kwargs: dict              # passed to models.build_model
    train_kwargs: dict              # passed to train.train (epochs, lr, bs, loss)
    resolution: int
    to_physical: Callable = lambda y: y          # field task: undo the output normalization
    tolerances: dict = field(default_factory=dict)
    at_resolution: Optional[Callable] = None     # optional: s -> (X_s, Y_s_physical) for the resolution sweep
    info: dict = field(default_factory=dict)     # provenance (DOI, licence, sizes...), saved in meta.json
    predict_bs: int = 32
    # crack task only. Defaults keep the behaviour of pfm1: exit-point decision, every pixel counted, no extra baselines.
    decision_fn: Optional[Callable] = None       # (pred, true) -> (err_px, ok, name); replaces the exit point
    metric_mask: Optional[torch.Tensor] = None   # (H, W) bool, True = pixel excluded from Dice and chamfer
    baselines: Optional[dict] = None             # name -> (1, 1, H, W) prediction; replaces persistence
    sensitivity_select: int = 80                 # training samples used to rank layers
    useful_needs_decision: bool = False          # True: useful per sample = Dice ok AND decision ok (mmcp)


def _darcy(**kw):
    from . import darcy
    return darcy.load(**kw)


def _pfm1(**kw):
    from . import pfm_hamdi
    return pfm_hamdi.load(variant="lite_1crack", **kw)


def _mmcp(**kw):
    from . import mmcp
    return mmcp.load(**kw)


DATASETS = {
    "darcy": _darcy,
    "pfm1": _pfm1,          # Hamdi et al., phase-field fracture, 1 crack (the "rupture" case of v1-v4)
    "rupture": _pfm1,       # alias kept for continuity with the notebooks
    "mmcp": _mmcp,          # Mechanical MNIST Crack Path (Mohammadzadeh & Lejeune), crack path varies per sample
}


def get_dataset(name, **kw):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[name](**kw)
