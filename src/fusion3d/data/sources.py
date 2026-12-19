"""Archive acquisition used by data preparation, independently of training."""

import io
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Protocol

from fusion3d.utils.files import sha256, write_json


def dataset_url(variable):
    """Read a dataset URL supplied by the user's local mise configuration."""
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
    def materialize(self, cache: Path) -> Path:
        """Return a local archive, downloading it when necessary."""
        ...


class LocalArchive:
    def __init__(self, path):
        self.path = Path(path)

    def materialize(self, cache: Path) -> Path:
        if not self.path.is_file():
            raise ValueError(f"Archive does not exist: {self.path}")
        return self.path


class HttpArchive:
    def __init__(self, url):
        if not url.startswith("https://"):
            raise ValueError("Dataset downloads require HTTPS")
        self.url = url

    def materialize(self, cache: Path) -> Path:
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
    def __init__(self, url):
        self.url = url
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=30
        ) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.position = 0
        self.transferred = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative ZIP offset")
        return self.position

    def read(self, size=-1):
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
