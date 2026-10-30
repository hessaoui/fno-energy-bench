"""Execution variants of one trained model: precision x (eager | CUDA Graph | torch.compile)."""
import copy

import torch

from .env import CAN_BF16, CAN_FP8, DEV
from .models import SpectralConv2d
from .precision import make_emulated, to_fp8_convs


class GraphRunner:
    """Capture one CUDA Graph per input shape, then replay it: one launch instead of hundreds."""

    def __init__(self, fn):
        self.fn, self.graphs = fn, {}

    @torch.no_grad()
    def __call__(self, x):
        key = (tuple(x.shape), x.dtype)
        if key not in self.graphs:
            static_in = x.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.fn(static_in)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = self.fn(static_in)
            self.graphs[key] = (g, static_in, static_out)
        g, si, so = self.graphs[key]
        si.copy_(x)
        g.replay()
        return so


def check(fn, probe, ref, name, tol=0.25, log=print):
    """A variant is kept only if it runs, stays finite and stays within `tol` of FP32 on the probe."""
    try:
        with torch.no_grad():
            y = fn(probe).float()
        if not torch.isfinite(y).all():
            raise ValueError("non-finite values")
        err = ((y - ref).norm() / ref.norm().clamp(min=1e-12)).item()
        if err > tol:
            raise ValueError(f"too far from FP32 ({err:.2f})")
        return True
    except Exception as e:
        log(f"variant {name} discarded: {str(e).splitlines()[0][:150]}")
        return False


def build_variants(model, probe, emulated=True, accel=True, compile_=True, log=print):
    """{name: (function, measured_for_real)}; inputs and outputs in FP32.
    Emulated formats are measured for accuracy only (measured_for_real=False)."""
    model = model.float().eval().to(DEV)
    probe = probe[:2].to(DEV)
    with torch.no_grad():
        ref = model(probe).float()
    v = {"fp32": (lambda x: model(x), True)}
    mods = {"fp32": (model, torch.float32)}
    if DEV == "cuda":
        m16f = copy.deepcopy(model).half().eval()
        for mod in m16f.modules():
            if isinstance(mod, SpectralConv2d):
                mod.fft_half = True
        fn = lambda x: m16f(x.half()).float()
        if check(fn, probe, ref, "fp16_fft16", log=log):
            v["fp16_fft16"] = (fn, True)
            mods["fp16_fft16"] = (m16f, torch.float16)
        if CAN_BF16:
            mbf = copy.deepcopy(model).to(torch.bfloat16).eval()
            v["bf16"] = (lambda x: mbf(x.to(torch.bfloat16)).float(), True)
            mods["bf16"] = (mbf, torch.bfloat16)
        if CAN_FP8:
            try:
                m8 = to_fp8_convs(copy.deepcopy(model).to(torch.bfloat16).eval())
                fn = lambda x: m8(x.to(torch.bfloat16)).float()
                if check(fn, probe, ref, "fp8_conv", log=log):
                    v["fp8_conv"] = (fn, True)
                    mods["fp8_conv"] = (m8, torch.bfloat16)
            except Exception as e:
                log(f"variant fp8_conv discarded: {str(e).splitlines()[0][:200]}")
        if accel:
            for base in [b for b in ["fp32", "fp16_fft16", "bf16", "fp8_conv"] if b in v]:
                gr = GraphRunner(v[base][0])
                if check(gr, probe, ref, f"{base}+graph", log=log):
                    v[f"{base}+graph"] = (gr, True)
        if compile_:
            for base in [b for b in ["fp16_fft16", "fp8_conv"] if b in mods]:
                for mode, suffix in [(None, "+compile"), ("reduce-overhead", "+compile+graph")]:
                    try:
                        src, cast = mods[base]
                        cm = torch.compile(src, dynamic=False, mode=mode)
                        fn = (lambda cm, cast: (lambda x: cm(x.to(cast)).float()))(cm, cast)
                        if check(fn, probe, ref, f"{base}{suffix}", log=log):
                            v[f"{base}{suffix}"] = (fn, True)
                    except Exception as e:
                        log(f"variant {base}{suffix} discarded: {str(e).splitlines()[0][:200]}")
    if emulated:
        for fmt in (["fp8_e4m3", "fp8_e5m2", "fp4"] if CAN_BF16 else ["bf16", "fp8_e4m3", "fp8_e5m2", "fp4"]):
            me = make_emulated(model, fmt)
            v[f"{fmt}_emul"] = ((lambda me: (lambda x: me(x)))(me), False)
    return v
