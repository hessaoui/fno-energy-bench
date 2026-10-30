"""Phase-field fracture dataset of Hamdi et al. (arXiv 2507.07237), Harvard Dataverse.
Input: damage at time steps t = 0..9; target: final damage (t = 100). Files are downloaded once
into <work_dir>/pfm and reused by every run. Check the dataset licence before republishing any of it."""
import glob
import os

import numpy as np
import torch

from . import Dataset
from ..metrics import broken

BASE = "https://dataverse.harvard.edu"
DOIS = {"lite_1crack": "10.7910/DVN/J9QVSD", "lite_2crack": "10.7910/DVN/DTKMZK",
        "lite_3crack": "10.7910/DVN/NRZZRC", "tension_spect": "10.7910/DVN/YLQGUO"}
T_IN = 10
MAX_GB = 12.0


def _session():
    import requests
    s = requests.Session()
    # Dataverse answers 403 to requests without a browser-like User-Agent
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"})
    return s


def _local_h5(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "**/*.hdf5"), recursive=True)
                  + glob.glob(os.path.join(data_dir, "**/*.h5"), recursive=True))


def _download(doi, data_dir, n_files, log):
    s = _session()
    r = s.get(f"{BASE}/api/datasets/:persistentId/", params={"persistentId": f"doi:{doi}"}, timeout=60)
    r.raise_for_status()
    files = [(f["dataFile"]["id"], f["dataFile"]["filename"], f["dataFile"].get("filesize", 0))
             for f in r.json()["data"]["latestVersion"]["files"]]
    chosen = [f for f in files if f[1].endswith((".hdf5", ".h5"))][:n_files]
    kept, tot = [], 0
    for f_ in chosen:
        if (tot + f_[2]) / 1e9 > MAX_GB:
            break
        kept.append(f_)
        tot += f_[2]
    log(f"{len(files)} files in the dataset; {len(kept)} kept ({tot / 1e9:.2f} GB)")
    for k, (fid, name, _) in enumerate(kept):
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            continue
        with s.get(f"{BASE}/api/access/datafile/{fid}", stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(path + ".part", "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(path + ".part", path)
        if k % 40 == 0:
            log(f"  {k + 1}/{len(kept)}")


def load(work_dir, quick=False, data_seed=0, log=print, variant="lite_1crack"):
    import h5py
    doi = DOIS[variant]
    n_files = 12 if quick else 400
    data_dir = os.environ.get("PFM_DIR", os.path.join(work_dir, "pfm"))
    os.makedirs(data_dir, exist_ok=True)
    if len(_local_h5(data_dir)) < n_files:
        try:
            _download(doi, data_dir, n_files, log)
        except Exception as e:
            log(f"automatic download failed: {e}")
    paths = _local_h5(data_dir)[:n_files]
    if not paths:
        raise RuntimeError(f"no HDF5 file in {data_dir}")
    X_list, Y_list = [], []
    for p in paths:
        with h5py.File(p, "r") as f:
            d = f[list(f.keys())[0]]["data"]
            X_list.append(np.asarray(d[0, :T_IN], dtype=np.float32))
            Y_list.append(np.asarray(d[0, -1], dtype=np.float32))
    X = torch.tensor(np.stack(X_list)).clamp(0, 1)
    Y = torch.tensor(np.stack(Y_list)).unsqueeze(1).clamp(0, 1)
    n_tr = int(0.6 * len(X))   # deterministic split: sorted file names (same as notebooks v3-v4)
    Yte = Y[n_tr:]
    share_broken = float(broken(Yte > 0.5).float().mean())
    log(f"{len(X)} simulations | train {n_tr} / test {len(X) - n_tr} | broken specimens in test: {share_broken:.0%}")
    return Dataset(
        name="pfm1", task="crack", weights_name="fno_rupture",
        X_train=X[:n_tr], Y_train=Y[:n_tr], X_test=X[n_tr:], Y_test=Yte,
        model_kwargs=dict(cin=T_IN, cout=1, modes=8 if quick else 16, width=16 if quick else 32, residual_last=True),
        train_kwargs=dict(epochs=3 if quick else 200, lr=1e-3, bs=8, loss="mse_dice"),
        resolution=int(X.shape[-1]), tolerances=dict(dice_tol=0.7, exit_px=5.0), predict_bs=8,
        info=dict(source="Hamdi et al., Harvard Dataverse", doi=doi, variant=variant, n_sims=len(X),
                  n_test=len(X) - n_tr, t_in=T_IN, broken_share_test=share_broken,
                  licence="to check before any redistribution"),
    )
