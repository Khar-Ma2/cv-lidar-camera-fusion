"""Вибір пристрою та синхронізоване вимірювання часу прямого проходу."""

import torch


def prepare_device(requested, threads=4):
    """Вибрати cpu/cuda за requested та повернути torch.device.

    auto використовує CUDA за наявності. Установлює threads CPU-потоків
    і вимикає TF32 для порівняння числових результатів CPU та GPU.
    Явний запит недоступної CUDA спричиняє ValueError.
    """
    torch.set_num_threads(threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    name = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна")
    return torch.device(name)


def synchronize(device):
    """Дочекатися завершення CUDA-операцій перед заміром часу; для CPU нічого не робити."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
