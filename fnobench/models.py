"""Neural operators. Each model is built from the dataset's `model_kwargs`.

To add an architecture: write the class, then register it in `build_model`.
Low-precision code (precision.py) quantizes nn.Conv2d and SpectralConv2d layers;
a new architecture with other layer types must be added to `QUANT_TYPES` there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Spectral layer. Weights stored as separate real and imaginary parts (real einsums).
    FFT in FP32 by default; in FP16 if fft_half=True and the model is FP16 (cuFFT has no BF16 FFT),
    with per-sample dynamic scaling to avoid overflow (the layer is linear, so scaling is exact)."""

    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        scale = 1.0 / (cin * cout)
        self.m1, self.m2 = m1, m2
        self.fft_half = False
        self.wr = nn.Parameter(scale * torch.randn(2, cin, cout, m1, m2))
        self.wi = nn.Parameter(scale * torch.randn(2, cin, cout, m1, m2))

    @staticmethod
    def _cmul(xr, xi, wr, wi):
        er = torch.einsum("bixy,ioxy->boxy", xr, wr) - torch.einsum("bixy,ioxy->boxy", xi, wi)
        ei = torch.einsum("bixy,ioxy->boxy", xr, wi) + torch.einsum("bixy,ioxy->boxy", xi, wr)
        return er, ei

    def forward(self, x):
        B, C, H, W = x.shape
        dt = x.dtype
        half_fft = self.fft_half and dt == torch.float16
        fdt = torch.float16 if half_fft else torch.float32
        if half_fft:
            sc = x.detach().abs().amax(dim=(1, 2, 3), keepdim=True).float().clamp(min=1e-3)
            x = (x.float() / sc).to(dt)
        xf = torch.fft.rfft2(x if half_fft else x.float(), norm="ortho")
        xr, xi = xf.real.to(dt), xf.imag.to(dt)
        wr, wi = self.wr.to(dt), self.wi.to(dt)
        cout = self.wr.shape[2]
        outr = torch.zeros(B, cout, H, W // 2 + 1, device=x.device, dtype=fdt)
        outi = torch.zeros_like(outr)
        m1, m2 = self.m1, self.m2
        r, i = self._cmul(xr[:, :, :m1, :m2], xi[:, :, :m1, :m2], wr[0], wi[0])
        outr[:, :, :m1, :m2], outi[:, :, :m1, :m2] = r.to(fdt), i.to(fdt)
        r, i = self._cmul(xr[:, :, -m1:, :m2], xi[:, :, -m1:, :m2], wr[1], wi[1])
        outr[:, :, -m1:, :m2], outi[:, :, -m1:, :m2] = r.to(fdt), i.to(fdt)
        spec = torch.view_as_complex(torch.stack([outr, outi], dim=-1).contiguous())
        out = torch.fft.irfft2(spec, s=(H, W), norm="ortho")
        if half_fft:
            out = out.float() * sc
        return out.to(dt)


class FNO2d(nn.Module):
    def __init__(self, cin=1, cout=1, modes=12, width=32, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(cin + 2, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj1 = nn.Conv2d(width, 128, 1)
        self.proj2 = nn.Conv2d(128, cout, 1)

    def forward(self, x):
        B, _, H, W = x.shape
        gx = torch.linspace(0, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        gy = torch.linspace(0, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        x = self.lift(torch.cat([x, gx, gy], dim=1))
        for k, (s, w) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + w(x)
            if k < len(self.spec) - 1:
                x = F.gelu(x)
        return self.proj2(F.gelu(self.proj1(x)))


class ResidualLast(nn.Module):
    """Output = last input time step + correction predicted by the network (fracture)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return x[:, -1:] + self.net(x)


MODELS = ("fno",)


def build_model(name, cin, cout, modes, width, layers=4, residual_last=False):
    if name == "fno":
        net = FNO2d(cin=cin, cout=cout, modes=modes, width=width, layers=layers)
    elif name == "deeponet":
        raise NotImplementedError("DeepONet: to be added (Goswami group variants). See CLAUDE.md, 'Adding a model'.")
    else:
        raise ValueError(f"unknown model {name!r}; available: {MODELS}")
    return ResidualLast(net) if residual_last else net
