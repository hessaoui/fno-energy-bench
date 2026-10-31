"""CPU smoke tests: run before any full GPU run (pytest -q)."""
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fnobench.models import build_model                       # noqa: E402
from fnobench.precision import fake_quant, make_emulated      # noqa: E402


def test_fp8_e4m3_roundtrip_error_is_small():
    x = torch.randn(1000)
    err = ((fake_quant(x, "fp8_e4m3") - x).norm() / x.norm()).item()
    assert err < 0.05


def test_fp4_grid_values():
    y = fake_quant(torch.linspace(-6, 6, 64), "fp4")
    assert torch.isfinite(y).all()


def test_emulation_does_not_modify_original():
    m = build_model("fno", cin=1, cout=1, modes=4, width=16)
    before = [p.clone() for p in m.parameters()]
    make_emulated(m, "fp4")
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


def test_quick_run_darcy(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--data", "darcy", "--quick",
                        "--stages", "accuracy", "batch", "--work", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    runs = os.listdir(tmp_path / "results" / "runs")
    assert len(runs) == 1
    for f in ["meta.json", "accuracy.csv", "bench_batch.csv", "policy.csv"]:
        assert (tmp_path / "results" / "runs" / runs[0] / f).exists()


def test_quick_weights_never_share_a_name_with_full_weights(tmp_path):
    sys.path.insert(0, ROOT)
    import run
    from types import SimpleNamespace
    ds = SimpleNamespace(weights_name="fno_darcy", name="darcy")
    full = [os.path.basename(run.weights_path("w", ds, "fno", s)) for s in (0, 1)]
    quick = [os.path.basename(run.weights_path("w", ds, "fno", s, quick=True)) for s in (0, 1)]
    assert full == ["fno_darcy.pt", "fno_darcy_s1.pt"]
    assert quick == ["fno_darcy_quick.pt", "fno_darcy_quick_s1.pt"]
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--data", "darcy", "--quick",
                        "--stages", "accuracy", "--work", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "fno_darcy_quick.pt").exists() and not (tmp_path / "fno_darcy.pt").exists()
