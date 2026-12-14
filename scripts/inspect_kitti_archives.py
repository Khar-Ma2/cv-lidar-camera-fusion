"""Inspect official KITTI ZIP contents using HTTP ranges, without downloading archives."""

import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


class RemoteZip(io.RawIOBase):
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
            raise ValueError("Inspection request exceeds the transfer limit")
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


def inspect(name):
    url = f"https://s3.eu-central-1.amazonaws.com/avg-kitti/{name}"
    remote = RemoteZip(url)
    result = {"url": url, "archive_bytes": remote.size, "etag": remote.etag}
    with zipfile.ZipFile(remote) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        result["files"] = len(files)
        result["directories"] = dict(Counter(str(Path(item.filename).parent) for item in files))
        result["examples"] = [item.filename for item in files[:8]]
        validation = [item for item in files if "/val_selection_cropped/image/" in item.filename]
        drives = Counter()
        cameras = Counter()
        for item in validation:
            match = re.search(r"(\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)", item.filename)
            if match:
                drives[match[1]] += 1
            camera = re.search(r"image_(0[23])", Path(item.filename).name)
            if camera:
                cameras[camera[1]] += 1
        result["validation_drives"] = dict(drives)
        result["validation_cameras"] = dict(cameras)
        result["validation_examples"] = [item.filename for item in validation[:3]]
        result["text"] = {}
        for item in files:
            lower = item.filename.lower()
            if item.file_size <= 100_000 and (
                "readme" in lower or lower.endswith(".txt") and "intrinsics" in lower
            ):
                if len(result["text"]) >= 6:
                    break
                result["text"][item.filename] = archive.read(item).decode("utf-8", errors="replace")
    result["transferred_bytes"] = remote.transferred
    return result


if __name__ == "__main__":
    output = Path("outputs/pretraining/kitti-archive-inspection.json")
    results = [inspect(name) for name in ("data_depth_selection.zip", "devkit_depth.zip")]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(json.dumps(result, indent=2))
