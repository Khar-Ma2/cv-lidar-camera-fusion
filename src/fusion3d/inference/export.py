"""Збереження прогнозованої сцени й параметрів камери."""

from pathlib import Path

import numpy as np

from fusion3d.report.figures import export_scene
from fusion3d.utils.files import write_json


def write_scene(
    output, sample, depth, record, metadata, *, exports=None, max_points=100000, timings=None
):
    """Зберегти прогноз depth у метрах та метадані одного кадру.

    sample містить CPU-тензори Dataset у навчальному нормуванні; record –
    ID і K із manifest. Переводить RGB у uint8, глибини – у метри й передає
    exports до export_scene. Записує scene.json, додає тривалості до timings
    за його наявності та повертає кількість точок у діапазоні експорту.
    """
    image = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    count = export_scene(
        output,
        image,
        sample["sparse"][0].numpy() * 80,
        depth,
        sample["target"][0].numpy() * 80,
        record["K"],
        exports=exports,
        max_points=max_points,
        timings=timings,
    )
    write_json(
        Path(output) / "scene.json",
        metadata
        | {
            "frame": record["id"],
            "K": record["K"],
            "points": count,
            "calibration_review_sha256": record.get("external_calibration_review_sha256"),
        },
    )
    return count
