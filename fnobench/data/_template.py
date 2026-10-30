"""Template for a new dataset. Copy to <name>.py, fill in `load`, register it in data/__init__.py.

Rules (see CLAUDE.md):
- the train/test split must be deterministic (fixed seed or sorted file names) and documented in `info`;
- normalization statistics come from the training set only;
- record provenance in `info`: source URL or DOI, licence, version, number of samples;
- choose `task`: "field" (useful if relative L2 < tolerance) or "crack" (decision metrics);
- declare tolerances explicitly and justify them in the paper, not after seeing the results.
"""
from . import Dataset


def load(work_dir, quick=False, data_seed=0, log=print):
    raise NotImplementedError("fill in: read the files, build X/Y train/test tensors (N, C, H, W), return Dataset(...)")
    # return Dataset(name="...", task="field", weights_name="fno_<name>",
    #                X_train=..., Y_train=..., X_test=..., Y_test=...,
    #                model_kwargs=dict(cin=..., cout=..., modes=..., width=...),
    #                train_kwargs=dict(epochs=..., lr=1e-3, bs=..., loss="l2"),
    #                resolution=..., tolerances=dict(rel_l2=...), info=dict(source=..., licence=...))
