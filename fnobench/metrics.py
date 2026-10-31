"""Accuracy and decision metrics."""
import numpy as np
import torch
import torch.nn.functional as F


def rel_l2(pred, true):
    d = (pred - true).flatten(1).norm(dim=1)
    n = true.flatten(1).norm(dim=1).clamp(min=1e-12)
    return d / n


def dice(pred, true, thr=0.5):
    p = (pred > thr).float().flatten(1)
    t = (true > thr).float().flatten(1)
    return (2 * (p * t).sum(1) + 1e-6) / (p.sum(1) + t.sum(1) + 1e-6)


def dice_tol(pred, true, r=2, thr=0.5):
    """Tolerant Dice: a crack pixel counts if it lies within r pixels of the other field."""
    p = (pred > thr).float()
    t = (true > thr).float()
    k = 2 * r + 1
    pd_ = F.max_pool2d(p, k, stride=1, padding=r)
    td = F.max_pool2d(t, k, stride=1, padding=r)
    prec = ((p * td).flatten(1).sum(1) + 1e-6) / (p.flatten(1).sum(1) + 1e-6)
    rec = ((t * pd_).flatten(1).sum(1) + 1e-6) / (t.flatten(1).sum(1) + 1e-6)
    return 2 * prec * rec / (prec + rec)


def exit_points(m):
    """Crack pixels on the domain boundary (where the crack leaves the specimen)."""
    b = np.zeros_like(m)
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
    return np.argwhere(m & b)


def exit_sides(pts, H, W):
    if not len(pts):
        return frozenset()
    return frozenset(s for s, ok in [("top", (pts[:, 0] == 0).any()), ("bottom", (pts[:, 0] == H - 1).any()),
                                     ("left", (pts[:, 1] == 0).any()), ("right", (pts[:, 1] == W - 1).any())] if ok)


def exit_metrics(pred, true, thr=0.5, cap=64.0):
    """Exit-point error (px, symmetric distance between boundary crack points) and exit sides."""
    errs, sides = [], []
    for p, t in zip((pred[:, 0] > thr).numpy(), (true[:, 0] > thr).numpy()):
        ep, et = exit_points(p), exit_points(t)
        if len(ep) == 0 or len(et) == 0:
            errs.append(cap)
        else:
            d = np.sqrt(((ep[:, None, :] - et[None, :, :]) ** 2).sum(-1))
            errs.append(min(cap, 0.5 * (d.min(1).mean() + d.min(0).mean())))
        sides.append(exit_sides(ep, *p.shape))
    return torch.tensor(errs, dtype=torch.float32), sides


def crack_centre_cols(field, rows, thr=0.5):
    """(N, len(rows)) mean column of the pixels > thr in each given row; NaN where the row has none."""
    m = field[:, 0, list(rows), :] > thr                                   # (N, R, W)
    cols = torch.arange(m.shape[-1], dtype=torch.float64)
    n = m.sum(-1)
    return torch.where(n > 0, (m.double() * cols).sum(-1) / n.clamp(min=1), torch.full(n.shape, float("nan"),
                                                                                       dtype=torch.float64))


class PathDecision:
    """Crack-path decision: path_err = max over `rows` of |centre column (pred) - centre column (true)| in px,
    capped at `cap` when either field has no crack pixel in one of the rows; ok if path_err <= tol_px."""
    name = "path"

    def __init__(self, rows, tol_px, cap=64.0, thr=0.5):
        self.rows, self.tol_px, self.cap, self.thr = tuple(rows), tol_px, cap, thr

    def __call__(self, pred, true):
        d = (crack_centre_cols(pred, self.rows, self.thr) - crack_centre_cols(true, self.rows, self.thr)).abs()
        err = torch.nan_to_num(d, nan=self.cap).clamp(max=self.cap).max(1).values.float()
        return err, err <= self.tol_px, self.name


def broken(mask):
    """'Broken specimen': the crack reaches two opposite boundaries."""
    m = mask[:, 0]
    return (m[:, 0, :].any(1) & m[:, -1, :].any(1)) | (m[:, :, 0].any(1) & m[:, :, -1].any(1))


def chamfer(pred, true, thr=0.5, cap=64.0):
    """Mean symmetric distance (px) between predicted and true crack."""
    from scipy import ndimage
    out = []
    for p, t in zip((pred[:, 0] > thr).numpy(), (true[:, 0] > thr).numpy()):
        if not p.any() or not t.any():
            out.append(cap)
            continue
        dt_t = ndimage.distance_transform_edt(~t)
        dt_p = ndimage.distance_transform_edt(~p)
        out.append(min(cap, 0.5 * (dt_t[p].mean() + dt_p[t].mean())))
    return torch.tensor(out)
