"""Бінарний PLY: little-endian XYZ float32 і RGB uint8."""

from pathlib import Path

import numpy as np

VERTEX = np.dtype(
    [(name, "<f4") for name in ("x", "y", "z")]
    + [(name, "u1") for name in ("red", "green", "blue")]
)
PROPERTIES = [
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
]


def write_ply(path, points, colors):
    """Записати XYZ points [N,3] і RGB colors uint8 [N,3] у бінарний PLY."""
    points, colors = np.asarray(points), np.asarray(colors)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("PLY points and colours must both have shape [N,3]")
    if not np.isfinite(points).all() or colors.dtype != np.uint8:
        raise ValueError("PLY requires finite points and uint8 colours")
    vertices = np.empty(len(points), dtype=VERTEX)
    for index, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, index]
    if not all(np.isfinite(vertices[name]).all() for name in ("x", "y", "z")):
        raise ValueError("Coordinates exceed float32 range")
    for index, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, index]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(points)}",
        *PROPERTIES,
        "end_header",
        "",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        vertices.tofile(stream)


def read_ply(path):
    """Прочитати PLY зі схемою XYZ float32 і RGB uint8; перевірити заголовок та довжину файлу."""
    with Path(path).open("rb") as stream:
        lines = []
        for _ in range(32):
            line = stream.readline(256)
            if not line.endswith(b"\n"):
                raise ValueError("Malformed PLY header")
            lines.append(line.decode("ascii").strip())
            if lines[-1] == "end_header":
                break
        if (
            len(lines) != 10
            or lines[:2] != ["ply", "format binary_little_endian 1.0"]
            or lines[3:9] != PROPERTIES
            or lines[-1] != "end_header"
        ):
            raise ValueError("Unsupported PLY schema")
        element = lines[2].split()
        if element[:2] != ["element", "vertex"] or len(element) != 3:
            raise ValueError("Missing vertex count")
        count = int(element[2])
        remaining = Path(path).stat().st_size - stream.tell()
        if count < 0 or count * VERTEX.itemsize != remaining:
            raise ValueError("PLY vertex count does not match file length")
        vertices = np.fromfile(stream, dtype=VERTEX, count=count)
    points = np.column_stack([vertices[key] for key in ("x", "y", "z")])
    colors = np.column_stack([vertices[key] for key in ("red", "green", "blue")])
    return points, colors
