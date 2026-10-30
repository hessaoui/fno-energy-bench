"""Training, and loading of shared weights (identical weights on every GPU)."""
import os

import torch
import torch.nn.functional as F

from .env import DEV
from .metrics import rel_l2


def train(model, Xtr, Ytr, epochs, lr=1e-3, bs=16, loss="l2", log=print):
    model.to(DEV).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x, y = Xtr[idx].to(DEV), Ytr[idx].to(DEV)
            p = model(x)
            if loss == "l2":
                l = rel_l2(p, y).mean()
            elif loss == "mse_dice":
                ps = torch.sigmoid(8 * (p - 0.5))
                soft = 1 - (2 * (ps * y).flatten(1).sum(1) + 1) / (ps.flatten(1).sum(1) + y.flatten(1).sum(1) + 1)
                l = F.mse_loss(p, y) + 0.5 * soft.mean()
            else:
                raise ValueError(f"unknown loss {loss!r}")
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item() * len(idx)
        sched.step()
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            log(f"epoch {ep:4d}  loss {tot / n:.4e}")
    return model.eval()


def train_or_load(model, path, log=print, **kw):
    """Reload weights if the file exists, otherwise train and save. Returns (model, 'loaded'|'trained')."""
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"))
        log(f"weights loaded from {path} (no retraining)")
        return model.to(DEV).eval(), "loaded"
    model = train(model, log=log, **kw)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    log(f"weights saved to {path}")
    return model, "trained"
