"""Метадані запуску, стани генераторів, checkpoint і перевірка пристрою."""

import hashlib
import importlib.metadata
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.dataset import DepthDataset, load_manifest


def seed_everything(seed, threads):
    """Задати seed Python/NumPy/PyTorch, число CPU-потоків і режим відтворюваності згорток."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def require_cuda():
    """Перевірити доступність CUDA прямим проходом згортки та повернути GPU-пристрій."""
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU; CPU training is disabled")
    device = torch.device("cuda")
    # Прямий прохід згортки виявляє несумісність PyTorch і драйвера до створення запуску.
    with torch.inference_mode():
        layer = torch.nn.Conv2d(1, 1, 3).to(device)
        layer(torch.ones(1, 1, 8, 8, device=device))
        torch.cuda.synchronize()
    return device


def preflight(config, *, gpu=True):
    """Перевірити дані до створення навчального запуску.

    Звіряє хеші, читає кадри всіх частин, перевіряє форми, crop і маски.
    За gpu=True також перевіряє CUDA; повертає manifest. Градієнтів
    та кроків оптимізатора ця перевірка не виконує.
    """
    manifest = load_manifest(config.manifest, verify_files=True)
    for split in ("fit", "dev", "test"):
        dataset = DepthDataset(config.manifest, split, seed=config.seed)
        for index in range(len(dataset)):
            sample = dataset[index]
            height, width = sample["target"].shape[-2:]
            if height % 8 or width % 8:
                raise ValueError(f"Frame dimensions must be divisible by 8: {sample['id']}")
            if split == "fit" and (height < config.crop[0] or width < config.crop[1]):
                raise ValueError(f"Training crop exceeds frame dimensions: {sample['id']}")
            if not sample["mask_in"].any():
                raise ValueError(f"No sparse input: {sample['id']}")
            if split != "fit" and not sample["held"].any():
                raise ValueError(f"No held-out pixels: {sample['id']}; review the sampler or data")
    if gpu:
        require_cuda()
    return manifest


def code_digest():
    """Повернути SHA-256 імен і вмісту Python-модулів fusion3d у стабільному порядку."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment():
    """Зібрати версії бібліотек, Git-ревізію, пристрій і налаштування для журналу запуску."""
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    return {
        "code_sha256": code_digest(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "numpy",
                "scipy",
                "pillow",
                "huggingface-hub",
                "matplotlib",
                "sympy",
                "tqdm",
            )
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "revision": revision,
        "dirty": dirty,
        "threads": torch.get_num_threads(),
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }


def rng_state():
    """Зберегти стани генераторів Python, NumPy, PyTorch і доступних CUDA-пристроїв."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    """Відновити генератори випадкових чисел зі словника rng_state після переривання."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def save_checkpoint(path, payload):
    """Записати payload через тимчасовий файл і атомарно замінити checkpoint за path."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class StopFlag:
    """Відкласти зупинку за SIGINT/SIGTERM до безпечного місця навчального циклу."""

    def __init__(self):
        """Створити прапорець запиту зупинки й сховище попередніх обробників сигналів."""
        self.requested = False
        self.previous = {}

    def __enter__(self):
        """Установити обробники SIGINT/SIGTERM, що лише піднімають прапорець requested."""
        import signal

        def request_stop(signum, frame):
            """Позначити запит зупинки без переривання поточного кроку оптимізатора."""
            self.requested = True

        for signum in (signal.SIGTERM, signal.SIGINT):
            self.previous[signum] = signal.signal(signum, request_stop)
        return self

    def __exit__(self, *exc):
        """Повернути попередні обробники сигналів після виходу з контексту."""
        import signal

        for signum, handler in self.previous.items():
            signal.signal(signum, handler)
