"""Darcy 2D: -div(a grad u) = 1 on the unit square, u = 0 on the boundary.
a = 12 or 3 from a thresholded Gaussian random field. Finite-difference solver.
Data are regenerated identically on every machine from `data_seed` (same as notebooks v1-v4 with seed 0)."""
import time

import numpy as np
import torch

from . import Dataset


def grf(n, s, rng, alpha=2.0, tau=3.0):
    k = np.fft.fftfreq(s, d=1.0 / s)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    coef = (4 * np.pi ** 2 * (KX ** 2 + KY ** 2) + tau ** 2) ** (-alpha / 2)
    noise = rng.standard_normal((n, s, s)) + 1j * rng.standard_normal((n, s, s))
    return np.real(np.fft.ifft2(noise * coef))


def solve_darcy(a):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    s = a.shape[0]
    h = 1.0 / (s + 1)
    N = s * s
    idx = np.arange(N).reshape(s, s)
    ap = np.pad(a, 1, mode="edge")
    hm = lambda x, y: 2 * x * y / (x + y)
    aE, aW = hm(a, ap[1:-1, 2:]), hm(a, ap[1:-1, :-2])
    aN, aS = hm(a, ap[2:, 1:-1]), hm(a, ap[:-2, 1:-1])
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [(aE + aW + aN + aS).ravel()]
    for m_, n_, w_ in [(idx[:, :-1], idx[:, 1:], aE[:, :-1]), (idx[:, 1:], idx[:, :-1], aW[:, 1:]),
                       (idx[:-1, :], idx[1:, :], aN[:-1, :]), (idx[1:, :], idx[:-1, :], aS[1:, :])]:
        rows.append(m_.ravel()); cols.append(n_.ravel()); vals.append(-w_.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return spla.spsolve(A, np.full(N, h * h)).reshape(s, s)


def darcy_set(n, s, seed):
    rng = np.random.default_rng(seed)
    a = np.where(grf(n, s, rng) >= 0, 12.0, 3.0)
    u = np.stack([solve_darcy(ai) for ai in a])
    return (torch.tensor(a, dtype=torch.float32).unsqueeze(1), torch.tensor(u, dtype=torch.float32).unsqueeze(1))


def load(work_dir, quick=False, data_seed=0, log=print):
    S = 32 if quick else 64
    n_train, n_test = (64, 16) if quick else (1000, 200)
    t0 = time.time()
    a_t, u_t = darcy_set(n_train + n_test, S, data_seed)
    log(f"Darcy: {len(a_t)} samples {S}x{S} generated in {time.time() - t0:.1f} s")
    a_mu, a_sd = a_t[:n_train].mean(), a_t[:n_train].std()
    u_mu, u_sd = u_t[:n_train].mean(), u_t[:n_train].std()
    Xa, Ya = (a_t - a_mu) / a_sd, (u_t - u_mu) / u_sd

    def at_resolution(s):
        n = 16 if quick else (200 if s <= 64 else (100 if s <= 128 else 40))
        a_s, u_s = darcy_set(n, s, data_seed + s)
        return (a_s - a_mu) / a_sd, u_s

    return Dataset(
        name="darcy", task="field", weights_name="fno_darcy",
        X_train=Xa[:n_train], Y_train=Ya[:n_train], X_test=Xa[n_train:], Y_test=Ya[n_train:],
        model_kwargs=dict(cin=1, cout=1, modes=8 if quick else 12, width=16 if quick else 32),
        train_kwargs=dict(epochs=3 if quick else 150, lr=1e-3, bs=16, loss="l2"),
        resolution=S, to_physical=lambda y: y * u_sd + u_mu,
        tolerances=dict(rel_l2=0.05), at_resolution=at_resolution,
        info=dict(source="synthetic (finite differences)", data_seed=data_seed, n_train=n_train, n_test=n_test),
    )
