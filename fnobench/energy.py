"""GPU energy measurement (NVML) and hardware description."""
import threading
import time

import numpy as np
import torch

from .env import CAN_BF16, CAN_FP8, CC, DEV

try:
    import pynvml
    pynvml.nvmlInit()
    NV = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception as e:   # CPU machine, or NVML missing
    pynvml, NV = None, None
    NVML_ERROR = str(e)
else:
    NVML_ERROR = None


class EnergyMeter:
    """Energy in joules: NVML cumulative counter when available, else integration of power samples."""

    def __init__(self):
        self.counter = False
        if NV is not None:
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(NV)
                self.counter = True
            except Exception:
                pass

    def start(self):
        self.t0 = time.perf_counter()
        if NV is None:
            return
        if self.counter:
            self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(NV)
        else:
            self.samples, self.run = [], True

            def loop():
                while self.run:
                    self.samples.append((time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(NV) / 1000))
                    time.sleep(0.01)
            self.th = threading.Thread(target=loop)
            self.th.start()

    def stop(self):
        T = time.perf_counter() - self.t0
        if NV is None:
            return T, float("nan")
        if self.counter:
            return T, (pynvml.nvmlDeviceGetTotalEnergyConsumption(NV) - self.e0) / 1000.0
        self.run = False
        self.th.join()
        if len(self.samples) < 2:
            return T, float("nan")
        t, p = map(np.array, zip(*self.samples))
        trap = getattr(np, "trapezoid", None) or np.trapz
        return T, float(trap(p, t))


def pstate():
    try:
        return int(pynvml.nvmlDeviceGetPerformanceState(NV)) if NV is not None else None
    except Exception:
        return None


def measure_true_idle(settle_s, measure_s):
    """True idle power (W). Must be called BEFORE any computation on the GPU."""
    time.sleep(settle_s)
    m = EnergyMeter()
    m.start()
    time.sleep(measure_s)
    T, E = m.stop()
    return E / T, pstate()


def host_info():
    """Host CPU: it sets the launch-bound floor at small batch, so it is part of the measurement."""
    import os
    import platform
    cpu = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        cpu = platform.processor() or None
    try:
        hostname = platform.node()
    except Exception:
        hostname = None
    return dict(cpu_model=cpu, cpu_count=os.cpu_count(), hostname=hostname, platform=platform.platform())


def gpu_info(idle_w):
    info = dict(device=DEV, torch=torch.__version__, capability=list(CC), idle_true_W=idle_w,
                bf16_real=CAN_BF16, fp8_real=CAN_FP8, nvml_error=NVML_ERROR, host=host_info())
    if NV is not None:
        s = lambda b: b.decode() if isinstance(b, bytes) else b
        info.update(name=s(pynvml.nvmlDeviceGetName(NV)), driver=s(pynvml.nvmlSystemGetDriverVersion()),
                    power_limit_W=pynvml.nvmlDeviceGetPowerManagementLimit(NV) / 1000,
                    sm_clock_max_MHz=pynvml.nvmlDeviceGetMaxClockInfo(NV, pynvml.NVML_CLOCK_SM))
        try:
            info["uuid"] = s(pynvml.nvmlDeviceGetUUID(NV))
        except Exception:
            pass
    return info


def gpu_tag(info):
    return info.get("name", DEV).replace("NVIDIA ", "").replace(" ", "_")


# Dense vendor peaks (TFLOP/s): FP32 without tensor cores; FP16/BF16 with tensor cores.
# RTX PRO 6000 (G4) not filled in: add it only with a cited vendor source.
PEAKS = {"T4": (8.1, 65.0), "L4": (30.3, 121.0), "A100": (19.5, 312.0), "H100": (67.0, 989.0)}


def peaks(info):
    return next((v for k, v in PEAKS.items() if k in info.get("name", "")), (float("nan"), float("nan")))
