"""Measurement: latency, raw and dynamic energy, A/A bands, kernel-time profile, FLOP count."""
import copy
import math
import time

import numpy as np
import torch

from .energy import EnergyMeter
from .env import DEV, sync
from .models import SpectralConv2d

PROTOCOL_FULL = dict(min_iters=32, min_time_s=5.0, warmup=20, idle_settle_s=15, idle_measure_s=10, aa_repeats=2,
                     batch_sweep=[1, 8, 32, 128], res_sweep=[64, 128, 256], res_sweep_batch=32,
                     crack_batches=[1, 32])
PROTOCOL_QUICK = dict(min_iters=8, min_time_s=0.5, warmup=3, idle_settle_s=1, idle_measure_s=1, aa_repeats=2,
                      batch_sweep=[1, 8], res_sweep=[32, 64], res_sweep_batch=8, crack_batches=[1, 8])


def make_batch(X, bs):
    return X[torch.arange(bs) % len(X)]


class Bench:
    def __init__(self, protocol, idle_w, gpu_tag, log=print):
        self.p, self.idle_w, self.gpu_tag, self.log = protocol, idle_w, gpu_tag, log
        self.errors = []

    @torch.no_grad()
    def one(self, fn, x):
        for _ in range(self.p["warmup"]):
            fn(x)
        sync()
        lat, n = [], 0
        m = EnergyMeter()
        m.start()
        t0 = time.perf_counter()
        while n < self.p["min_iters"] or time.perf_counter() - t0 < self.p["min_time_s"]:
            if DEV == "cuda":
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record(); fn(x); b.record(); b.synchronize()
                lat.append(a.elapsed_time(b))
            else:
                s = time.perf_counter(); fn(x); lat.append((time.perf_counter() - s) * 1e3)
            n += 1
        sync()
        T, E = m.stop()
        bs = x.shape[0]
        return dict(batch=bs, iters=n, wall_s=T, p50_ms=float(np.percentile(lat, 50)),
                    p99_ms=float(np.percentile(lat, 99)), power_W=E / T,
                    J_raw_per_sample=E / (n * bs), J_dyn_per_sample=(E - self.idle_w * T) / (n * bs))

    def run(self, variants, X, batch_sizes, case=""):
        """Interleaved A,B,C then A,B,C: the two measurements of each configuration give the A/A band."""
        rows = []
        for rep in range(self.p["aa_repeats"]):
            for name, (fn, measured) in variants.items():
                if not measured:
                    continue
                for bs in batch_sizes:
                    x = make_batch(X, bs).to(DEV)
                    try:
                        r = self.one(fn, x)
                    except torch.cuda.OutOfMemoryError:
                        self.log(f"out of memory: {name}, batch {bs}")
                        self.errors.append(dict(case=case, variant=name, batch=bs, error="out of memory"))
                        torch.cuda.empty_cache()
                        continue
                    except Exception as e:
                        msg = str(e).splitlines()[0][:300]
                        self.errors.append(dict(case=case, variant=name, batch=bs, error=msg))
                        self.log(f"measurement failed: {name}, batch {bs}: {msg}")
                        continue
                    r.update(variant=name, rep=rep)
                    rows.append(r)
                    del x
        groups = {}
        for r in rows:
            groups.setdefault((r["variant"], r["batch"]), []).append(r)
        band = lambda a: float(100 * (a.max() - a.min()) / abs(a.mean())) if len(a) > 1 and a.mean() else float("nan")
        out = []
        for (name, bs), rs in groups.items():
            e = np.array([r["J_raw_per_sample"] for r in rs])
            l = np.array([r["p50_ms"] for r in rs])
            out.append(dict(gpu=self.gpu_tag, case=case, variant=name, batch=bs, n_repeats=len(rs),
                            p50_ms=float(l.mean()), p99_ms=float(np.mean([r["p99_ms"] for r in rs])),
                            mJ_raw_per_sample=1e3 * float(e.mean()),
                            mJ_dyn_per_sample=1e3 * float(np.mean([r["J_dyn_per_sample"] for r in rs])),
                            aa_band_energy_pct=band(e), aa_band_latency_pct=band(l),
                            power_W=float(np.mean([r["power_W"] for r in rs]))))
        return out


def _self_time(evt):
    for a in ("self_device_time_total", "self_cuda_time_total", "self_cpu_time_total"):
        if hasattr(evt, a) and (DEV == "cuda" or a == "self_cpu_time_total"):
            return getattr(evt, a)
    return 0.0


def _category(name):
    n = name.lower()
    if "fft" in n:
        return "fft"
    if any(k in n for k in ("bmm", "matmul", "einsum", "aten::mm", "addmm", "scaled_mm")):
        return "einsum_matmul"
    if "conv" in n or "cudnn" in n:
        return "conv1x1"
    if any(k in n for k in ("copy_", "_to_copy", "fill_", "zero_", "cat", "stack", "clone", "contiguous")):
        return "copies_conversions"
    return "other_elementwise"


@torch.no_grad()
def profile_shares(fn, x, iters=10):
    """Share (%) of device time per kernel family."""
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn(x)
    sync()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEV == "cuda" else [])
    with profile(activities=acts) as prof:
        for _ in range(iters):
            fn(x)
        sync()
    tot = {}
    for evt in prof.key_averages():
        if evt.key.startswith("aten::"):
            tot[_category(evt.key)] = tot.get(_category(evt.key), 0.0) + _self_time(evt)
    s = sum(tot.values()) or 1.0
    return {k: 100 * v / s for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}


def flops_per_sample(model, shape):
    """(FLOP counted by PyTorch, FFT FLOP estimated as 2.5 N log2 N per channel and transform)."""
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(model).float().cpu().eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(torch.zeros(1, *shape))
    H, W = shape[-2:]
    fft = sum(2.5 * H * W * math.log2(H * W) * (mod.wr.shape[1] + mod.wr.shape[2])
              for mod in m.modules() if isinstance(mod, SpectralConv2d))
    return float(fc.get_total_flops()), fft
