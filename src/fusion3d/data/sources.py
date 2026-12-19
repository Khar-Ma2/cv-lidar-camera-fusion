"""Джерела архівів для підготовки даних, незалежні від навчального циклу."""

import io
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Protocol

from fusion3d.utils.files import sha256, write_json


def dataset_url(variable):
    """Отримати HTTPS-адресу зі змінної середовища variable.

    mise передає значення з ігнорованого mise.local.toml. Порожнє значення
    або інший протокол спричиняють ValueError до початку завантаження.
    """
    value = os.environ.get(variable, "").strip()
    if not value:
        raise ValueError(
            f"Set {variable} in mise.local.toml after registering on KITTI; "
            "see mise.local.example.toml"
        )
    if not value.startswith("https://"):
        raise ValueError(f"{variable} must contain an HTTPS URL")
    return value


class ArchiveSource(Protocol):
    """Інтерфейс джерела ZIP-архіву для підготовки даних."""

    def materialize(self, cache: Path) -> Path:
        """Повернути шлях до локального архіву, за потреби завантаживши його в cache."""
        ...


class LocalArchive:
    """Джерело вже завантаженого локального ZIP-файлу."""

    def __init__(self, path):
        """Зберегти шлях path до архіву без копіювання його в кеш."""
        self.path = Path(path)

    def materialize(self, cache: Path) -> Path:
        """Перевірити наявність архіву та повернути його шлях; cache тут не використовується."""
        if not self.path.is_file():
            raise ValueError(f"Archive does not exist: {self.path}")
        return self.path


class HttpArchive:
    """HTTPS-джерело архіву з кешуванням і перевіркою цілісності."""

    def __init__(self, url):
        """Зберегти URL; відхилити адреси з протоколом, відмінним від HTTPS."""
        if not url.startswith("https://"):
            raise ValueError("Dataset downloads require HTTPS")
        self.url = url

    def materialize(self, cache: Path) -> Path:
        """Повернути перевірений ZIP у cache або завантажити його.

        Кеш звіряється за URL і SHA-256 з download.json. Нове завантаження
        пише тимчасовий файл, перевіряє розмір і лише тоді перейменовує його.
        Неповний тимчасовий файл прибирається також у разі помилки.
        """
        cache.mkdir(parents=True, exist_ok=True)
        archive, receipt = cache / "archive.zip", cache / "download.json"
        if archive.exists() and receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["url"] == self.url and saved["sha256"] == sha256(archive):
                return archive
            raise ValueError("Cached archive differs; use a new cache directory")
        if archive.exists():
            raise ValueError("Cached archive has no download receipt")
        temporary = cache / "archive.zip.part"
        try:
            with urllib.request.urlopen(self.url, timeout=60) as response:
                size = int(response.headers["Content-Length"])
                if shutil.disk_usage(cache).free < size:
                    raise ValueError("Insufficient disk space for dataset archive")
                etag = response.headers.get("ETag")
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if temporary.stat().st_size != size:
                raise ValueError("Dataset download was truncated")
            checksum = sha256(temporary)
            temporary.replace(archive)
            write_json(receipt, {"url": self.url, "bytes": size, "etag": etag, "sha256": checksum})
        finally:
            temporary.unlink(missing_ok=True)
        return archive


class HttpRangeReader(io.RawIOBase):
    """Файлоподібний доступ до віддаленого ZIP через HTTP Range без повного завантаження."""

    def __init__(self, url):
        """Отримати через HEAD розмір та ETag архіву й установити позицію читання на початок."""
        self.url = url
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=30
        ) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.position = 0
        self.transferred = 0

    def seekable(self):
        """Повідомити zipfile, що джерело підтримує зміну позиції читання."""
        return True

    def tell(self):
        """Повернути поточну позицію в байтах від початку віддаленого архіву."""
        return self.position

    def seek(self, offset, whence=0):
        """Змінити позицію від початку, поточної позиції або кінця згідно з whence."""
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative ZIP offset")
        return self.position

    def read(self, size=-1):
        """Прочитати size байтів від поточної позиції запитом HTTP Range.

        Від’ємний size означає читання до кінця. Перевіряє відповідь сервера
        та незмінність архіву за ETag; оновлює позицію й лічильник переданих байтів.
        """
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b""
        if size > 64 * 1024 * 1024:
            raise ValueError("ZIP member request exceeds 64 MiB")
        end = self.position + size - 1
        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.position}-{end}", "If-Match": self.etag},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise ValueError("Server did not honor the range request")
            if response.headers.get("Content-Range") != f"bytes {self.position}-{end}/{self.size}":
                raise ValueError("Unexpected HTTP range")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Incomplete HTTP range")
        self.position += size
        self.transferred += size
        return data
