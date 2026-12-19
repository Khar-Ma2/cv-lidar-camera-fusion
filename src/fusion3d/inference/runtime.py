"""Device selection and synchronized inference timing."""

import torch


def prepare_device(requested, threads=4):
    torch.set_num_threads(threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    name = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна")
    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
