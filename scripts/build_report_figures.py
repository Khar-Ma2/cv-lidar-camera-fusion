"""Build report figures and numerical comparisons from the audited HF snapshot."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fusion3d.data.prepare import write_json


def main():
    evidence = Path("outputs/report-evidence")
    audit = json.loads((evidence / "checkpoint-audit.json").read_text())
    snapshot = Path(audit["snapshot"])
    metric_file = snapshot / "evaluations/kitti-large-finetune-dev/metrics.json"
    assert hashlib.sha256(metric_file.read_bytes()).hexdigest() == audit["evaluation_sha256"]
    evaluation = json.loads(metric_file.read_text())
    metrics = evaluation["metrics"]
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 180})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    for variant, label, color in (("m0", "RGB + LiDAR", "#2369a1"), ("m1", "LiDAR", "#c56722")):
        with (snapshot / f"runs/kitti-large-finetune/{variant}/metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        ax.plot(
            np.arange(1, len(rows) + 1),
            [float(row["dev_mae_m"]) for row in rows],
            marker="o",
            label=label,
            color=color,
        )
    ax.set(xlabel="Completed epoch", ylabel="Dev MAE on H (m)", xticks=np.arange(1, 11))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(figures / "large-learning-curves.png")
    plt.close(fig)
    methods = ["B1", "B2", "M1", "M0"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    for ax, metric, label in zip(axes, ("mae_m", "rmse_m"), ("MAE (m)", "RMSE (m)"), strict=True):
        values = [metrics[method]["held"][metric] for method in methods]
        ax.bar(methods, values, color=["#aaa", "#888", "#c56722", "#2369a1"])
        ax.set(ylabel=label, ylim=(0, max(values) * 1.18))
        ax.bar_label(ax.containers[0], fmt="%.4f", padding=3)
    fig.savefig(figures / "large-method-comparison.png")
    plt.close(fig)
    bins = evaluation["distance_bins_held"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    for method in methods:
        ax.plot(
            [v["lower_m"] + 5 for v in bins[method]],
            [v["mae_m"] for v in bins[method]],
            marker="o",
            label=method,
        )
    ax.set(xlabel="Target depth bin centre (m)", ylabel="Dev MAE on H (m)", ylim=(0, None))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(figures / "large-depth-bins.png")
    plt.close(fig)
    m0, m1 = metrics["M0"]["held"], metrics["M1"]["held"]
    comparisons = {
        "evaluation_sha256": audit["evaluation_sha256"],
        "rgb_advantage_mm": float((np.float64(m1["mae_m"]) - m0["mae_m"]) * 1000),
        "rgb_advantage_percent": float((1 - np.float64(m0["mae_m"]) / m1["mae_m"]) * 100),
        "rgb_rmse_advantage_mm": float((np.float64(m1["rmse_m"]) - m0["rmse_m"]) * 1000),
        "m0_vs_b2_mae_improvement_percent": float(
            (1 - np.float64(m0["mae_m"]) / metrics["B2"]["held"]["mae_m"]) * 100
        ),
        "target_coverage_percent": float(
            np.float64(metrics["M0"]["mask_t"]["pixels"]) / (203 * 352 * 1216) * 100
        ),
        "rgb_better_mae_bins": [
            v["lower_m"]
            for v, w in zip(bins["M0"], bins["M1"], strict=True)
            if v["mae_m"] < w["mae_m"]
        ],
        "metrics": metrics,
        "distance_bins_held": bins,
    }
    assert sum(v["pixels"] for v in bins["M0"]) == m0["pixels"]
    write_json(evidence / "results-checks.json", comparisons)
    print(
        json.dumps(
            {k: v for k, v in comparisons.items() if k not in {"metrics", "distance_bins_held"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
