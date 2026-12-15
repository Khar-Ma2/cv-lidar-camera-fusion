"""Compute intervention summaries and a chart from the saved dev-only diagnostic report."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from fusion3d.data.prepare import sha256, write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def summarize(run):
    run = Path(run)
    source = run / "diagnostics.json"
    result = json.loads(source.read_text())
    if result["split"] != "dev":
        raise ValueError("This summary is restricted to dev diagnostics")
    weights = np.array([frame["held"]["M0_original"]["pixels"] for frame in result["frames"]])
    changes = {
        name: float(
            np.average(
                [frame["mean_prediction_change_m"][name] for frame in result["frames"]],
                weights=weights,
            )
        )
        for name in result["metrics"]
    }
    analysis = {
        "diagnostics_sha256": sha256(source),
        "summary_script_sha256": sha256(__file__),
        "frames": len(result["frames"]),
        "prediction_change_m_pixel_weighted": changes,
        "M0_minus_M1_dev_mae_m": float(
            np.subtract(
                result["metrics"]["M0_original"]["held"]["mae_m"],
                result["metrics"]["M1"]["held"]["mae_m"],
            )
        ),
        "sparse_target_overlap_mae_m": float(
            np.divide(
                result["audit"]["overlap_absolute_error_m"], result["audit"]["overlap_pixels"]
            )
        ),
    }
    write_json(run / "analysis.json", analysis)
    names = list(result["metrics"])
    figure, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    for axis, key, title in zip(
        axes,
        ("held", "rgb_edge"),
        ("All held-out dev pixels", "Held-out pixels at RGB edges"),
        strict=True,
    ):
        scores = [result["metrics"][name][key]["mae_m"] for name in names]
        axis.barh(names, scores, color=["#4477aa"] * (len(names) - 1) + ["#228833"])
        axis.invert_yaxis()
        axis.set(xlabel="MAE (m), lower is better", title=title, xlim=(0, None))
        for index, score in enumerate(scores):
            axis.text(score, index, f" {score:.4f}", va="center", fontsize=8)
    figure.suptitle("Fixed checkpoints on dev; altered RGB may be out of distribution")
    figure.savefig(run / "comparison.png", dpi=140)
    plt.close(figure)
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="outputs/kitti-rgb-diagnostics")
    summarize(parser.parse_args().run)
