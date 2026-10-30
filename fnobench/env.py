"""Device, numerical settings and working directory, shared by every module."""
import os

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# "FP32" means true FP32: no TF32 on Ampere, Ada, Hopper or Blackwell.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
try:
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64   # one compilation per batch size
except Exception:
    pass

CC = torch.cuda.get_device_capability() if DEV == "cuda" else (0, 0)
CAN_BF16 = CC >= (8, 0)                                    # Ampere and newer
CAN_FP8 = CC >= (8, 9) and hasattr(torch, "_scaled_mm")    # Ada, Hopper, Blackwell


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def free_gpu():
    """Release memory held by CUDA Graph pools and torch.compile caches."""
    import gc
    gc.collect()
    if DEV == "cuda":
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def default_work_dir():
    """WORK_DIR if set; in Colab, the Drive folder used since v4; otherwise ./work."""
    if "WORK_DIR" in os.environ:
        return os.environ["WORK_DIR"]
    drive = "/content/drive/MyDrive/These_FNO_inference"
    if os.path.isdir(drive):
        return drive
    return os.path.abspath("work")
