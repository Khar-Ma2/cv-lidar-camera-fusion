"""Check the published final test evaluation and reproduce its report tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download

from fusion3d.data.prepare import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--revision", help="HF revision; defaults to the current published snapshot"
    )
    args = parser.parse_args()
    repo = "kharma1/cv-lidar-camera-fusion"
    revision = args.revision or HfApi(token=False).model_info(repo).sha
    remote = "evaluations/kitti-large-finetune-test"
    root = Path(
        snapshot_download(repo, revision=revision, allow_patterns=f"{remote}/*", token=False)
    )
    path = root / remote / "metrics.json"
    result = json.loads(path.read_text())
    audit = json.loads(Path("outputs/report-evidence/checkpoint-audit.json").read_text())
    expected = {k.upper(): v["best_sha256"] for k, v in audit["variants"].items()}
    assert result["split"] == "test" and len(result["frames"]) == 251
    assert result["manifest_sha256"] == audit["manifest_sha256"]
    assert result["checkpoints"] == expected
    assert len({frame["id"] for frame in result["frames"]}) == 251
    assert all(frame["id"].startswith("2011_10_03_drive_0047_sync_") for frame in result["frames"])
    metrics = result["metrics"]
    for mask in ("held", "mask_t"):
        counts = [item[mask]["pixels"] for item in metrics.values()]
        assert len(set(counts)) == 1 and counts[0] > 0
        assert all(item[mask]["empty_frames"] == 0 for item in metrics.values())
    m0, m1 = metrics["M0"]["held"], metrics["M1"]["held"]
    comparison = {
        "revision": revision,
        "snapshot": str(root),
        "metrics_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checkpoints": result["checkpoints"],
        "frames": 251,
        "manifest_sha256": result["manifest_sha256"],
        "rgb_mae_advantage_mm": float((np.float64(m1["mae_m"]) - m0["mae_m"]) * 1000),
        "rgb_mae_advantage_percent": float((1 - np.float64(m0["mae_m"]) / m1["mae_m"]) * 100),
        "rgb_rmse_advantage_mm": float((np.float64(m1["rmse_m"]) - m0["rmse_m"]) * 1000),
        "m0_vs_b2_mae_improvement_percent": float(
            (1 - np.float64(m0["mae_m"]) / metrics["B2"]["held"]["mae_m"]) * 100
        ),
        "metrics": metrics,
        "evaluation_device": result["evaluation_device"],
        "environment": result["environment"],
        "limitations": [
            "Previously inspected project test drive; not a new independent holdout",
            "One seed and one test drive; no statistical significance claim",
        ],
    }
    output = Path("outputs/report-evidence")
    write_json(output / "test-checks.json", comparison)
    lines = [
        "| Метод | MAE H, м | RMSE H, м | MAE M_T, м | RMSE M_T, м |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("B1", "B2", "M1", "M0"):
        h, t = metrics[name]["held"], metrics[name]["mask_t"]
        lines.append(
            f"| {name} | {h['mae_m']:.6f} | {h['rmse_m']:.6f} | "
            f"{t['mae_m']:.6f} | {t['rmse_m']:.6f} |"
        )
    (output / "test-table.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {k: v for k, v in comparison.items() if k not in {"snapshot", "environment"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
