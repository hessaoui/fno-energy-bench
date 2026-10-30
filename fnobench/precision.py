"""Low precision: emulated formats (BF16, FP8 e4m3/e5m2, NVFP4-like FP4) and real FP8 1x1 convolutions."""
import copy

import torch
import torch.nn as nn

from .models import SpectralConv2d

QUANT_TYPES = (nn.Conv2d, SpectralConv2d)

# FP4 (E2M1): blocks of 16 values, block scale rounded to FP8 e4m3, plus one FP32 scale per tensor,
# as in Blackwell's NVFP4 format.
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fake_fp4(x, block=16):
    shape, n = x.shape, x.numel()
    flat = x.reshape(-1).float()
    pad = (-n) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    b = flat.view(-1, block)
    amax = b.abs().amax(1, keepdim=True).clamp(min=1e-12)
    s = amax / 6.0
    g = (s.amax() / 448.0).clamp(min=1e-12)
    s = (s / g).to(torch.float8_e4m3fn).float() * g
    s = s.clamp(min=1e-12)
    q = b / s
    grid = FP4_GRID.to(q.device)
    idx = (q.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    out = (torch.sign(q) * grid[idx] * s).reshape(-1)[:n]
    return out.view(shape).to(x.dtype)


EMUL_FMT = {"bf16": torch.bfloat16, "fp8_e4m3": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2, "fp4": None}


def fake_quant(x, fmt):
    if fmt == "fp4":
        return fake_fp4(x)
    dt = EMUL_FMT[fmt]
    if fmt.startswith("fp8"):
        fmax = torch.finfo(dt).max
        scale = fmax / x.detach().abs().amax().clamp(min=1e-12)   # per-tensor scale
        return (x * scale).to(dt).to(x.dtype) / scale
    return x.to(dt).to(x.dtype)


def quant_layers(model):
    """Names of quantizable layers."""
    return [n for n, m in model.named_modules() if isinstance(m, QUANT_TYPES)]


def make_emulated(model, fmt, only=None):
    """Emulate `fmt` (weights and layer inputs) on all quantizable layers, or only those in `only`."""
    m = copy.deepcopy(model).float().eval()

    def pre_hook(mod, inp):
        return tuple(fake_quant(t, fmt) if torch.is_tensor(t) else t for t in inp)
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, QUANT_TYPES) and (only is None or name in only):
                for p in mod.parameters(recurse=False):
                    p.copy_(fake_quant(p, fmt))
                mod.register_forward_pre_hook(pre_hook)
    return m


class FP8Conv1x1(nn.Module):
    """Real FP8 1x1 convolution (torch._scaled_mm, per-tensor scales), BF16 output.
    Only convolutions whose input and output channels are multiples of 16 are converted."""

    def __init__(self, conv):
        super().__init__()
        w = conv.weight.detach()[:, :, 0, 0].float()
        sw = (w.abs().amax() / 448.0).clamp(min=1e-12)
        self.register_buffer("w8", (w / sw).to(torch.float8_e4m3fn))
        self.register_buffer("sw", sw.reshape(()).float())
        self.register_buffer("bias", conv.bias.detach().to(torch.bfloat16))

    def forward(self, x):
        B, C, H, W = x.shape
        a = x.permute(0, 2, 3, 1).reshape(-1, C).contiguous()   # row-major is required (batch-1 bug in v3)
        sa = (a.abs().amax().float() / 448.0).clamp(min=1e-12)
        a8 = (a.float() / sa).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(a8, self.w8.t(), scale_a=sa, scale_b=self.sw, out_dtype=torch.bfloat16)
        out = out + self.bias
        return out.view(B, H, W, -1).permute(0, 3, 1, 2)


def to_fp8_convs(model_bf16):
    for _, mod in list(model_bf16.named_modules()):
        for cname, child in list(mod.named_children()):
            if (isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1)
                    and child.in_channels % 16 == 0 and child.out_channels % 16 == 0):
                setattr(mod, cname, FP8Conv1x1(child))
    return model_bf16
