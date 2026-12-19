"""Хеші файлів та атомарний запис JSON для даних і результатів."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    """Обчислити SHA-256 вмісту файлу path і повернути шістнадцятковий рядок."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Записати value як UTF-8 JSON за path через тимчасовий файл з атомарною заміною."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)
