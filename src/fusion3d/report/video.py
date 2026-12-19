"""Відео з прогнозів послідовності, оберту 3D-хмари та збережених метрик."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from fusion3d.report.figures import cloud_image
from fusion3d.utils.camera import backproject
from fusion3d.utils.ply import write_ply


class Video:
    """Потокове кодування кадрів Matplotlib у H.264 через FFmpeg."""

    def __init__(self, path):
        """Відкрити FFmpeg для запису path: RGB 1440×900, 24 кадри/с, без аудіо."""
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1440x900",
                "-framerate",
                "24",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def frame(self, figure, repeats=1):
        """Передати растровий вміст figure у FFmpeg repeats разів для заданої тривалості кадру."""
        figure.canvas.draw()
        pixels = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].tobytes()
        for _ in range(repeats):
            self.process.stdin.write(pixels)

    def close(self):
        """Закрити потік кадрів і дочекатися FFmpeg; за помилки кодування підняти RuntimeError."""
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("Video encoding failed")


def sequence_clip(args, spec):
    """Створити sequence.mp4 зі справжніх RGB/LiDAR і збережених прогнозів; spec описує сусідні
    кадри.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9), dpi=100, layout="constrained")
    fig.suptitle(
        "Вхідні дані CNN                         Вихід CNN і його візуалізація", fontsize=20
    )
    images = []
    cmap = matplotlib.colormaps["turbo"].copy()
    cmap.set_bad("#eeeeee")
    for axis, title in zip(
        axes.flat,
        (
            "RGB камери",
            "Прогноз глибини M0, м",
            "Розріджений LiDAR, м",
            "Кольорові точки з прогнозованою глибиною",
        ),
        strict=True,
    ):
        axis.set_title(title, fontsize=14)
        axis.set_axis_off()
        if len(images) in (1, 2):
            artist = axis.imshow(np.zeros((352, 1216)), cmap=cmap, vmin=0, vmax=80)
            fig.colorbar(artist, ax=axis, fraction=0.025, pad=0.01, label="м")
        else:
            artist = axis.imshow(np.zeros((352, 1216, 3), dtype=np.uint8))
        images.append(artist)
    footer = fig.supxlabel("", fontsize=12)
    writer = Video(args.output / "sequence.mp4")
    for index, record in enumerate(spec["frames"]):
        with np.load(args.input / record["file"]) as data:
            rgb, sparse = data["image"], data["sparse"]
        with np.load(args.predictions / record["file"]) as data:
            depth = data["depth"]
        valid = np.isfinite(depth) & (depth >= 0.5) & (depth <= 80)
        points = backproject(depth, spec["K"], valid)
        colors = rgb[valid]
        images[0].set_data(rgb)
        images[1].set_data(depth)
        images[2].set_data(np.ma.masked_where((sparse <= 0) | (sparse > 80), sparse))
        images[3].set_data(cloud_image(points, colors, spec["K"], rgb.shape[:2]))
        footer.set_text(
            f"KITTI · кадр {record['id']} · {index + 1}/{len(spec['frames'])} · "
            "послідовні кадри, відтворення 10 кадрів/с\n"
            "Поїздка fit: демонстрація; оцінювання якості – на окремих 251 test-кадрах"
        )
        repeats = int(np.rint((index + 1) * 24 / 10) - np.rint(index * 24 / 10))
        writer.frame(fig, repeats)
    writer.close()
    plt.close(fig)
    print("Sequence animation complete", flush=True)


def orbit_clip(args, spec):
    """Зберегти повну PLY-хмару та orbit.mp4 з обертом її частини до 30 м."""
    record = spec["frames"][-1]
    with np.load(args.input / record["file"]) as data:
        rgb = data["image"]
    with np.load(args.predictions / record["file"]) as data:
        depth = data["depth"]
    valid = np.isfinite(depth) & (depth >= 0.5) & (depth <= 80)
    points = backproject(depth, spec["K"], valid)
    colors = rgb[valid]
    write_ply(args.output / "orbit-cloud.ply", points, colors)
    near = points[:, 2] <= 30
    points, colors = points[near], colors[near]
    count = len(points)
    if count > 40000:
        indices = np.random.default_rng(0).choice(count, 40000, replace=False)
        points, colors = points[indices], colors[indices]
    fig = plt.figure(figsize=(14.4, 9), dpi=100)
    fig.suptitle("3D-хмара точок · ближня частина до 30 м · орбітальний рух камери", fontsize=19)
    reference = fig.add_axes((0.02, 0.46, 0.31, 0.4))
    reference.imshow(rgb)
    reference.set_title(f"RGB кадру {record['id']}", fontsize=13)
    reference.set_axis_off()
    fig.text(
        0.025,
        0.32,
        "Колір точок – із RGB\nКоординати – з глибини CNN і калібрування\n\n"
        "Один кадр, лише видимі поверхні\nБез домальовування сітки або об’єктів\n"
        "Повна хмара 0.5–80 м – у PLY",
        fontsize=12,
        linespacing=1.6,
    )
    axis = fig.add_axes((0.35, 0.12, 0.62, 0.77), projection="3d")
    plot_points = points[:, (0, 2, 1)] * (1, 1, -1)
    axis.scatter(*plot_points.T, c=colors.astype(float) / 255, s=1.8, depthshade=False)
    axis.set_box_aspect(np.maximum(np.ptp(plot_points, axis=0), 0.01))
    axis.set(xlabel="X, праворуч (м)", ylabel="Z, уперед (м)", zlabel="Висота −Y (м)")
    for dimension in (axis.xaxis, axis.yaxis, axis.zaxis):
        dimension.set_major_locator(MaxNLocator(nbins=4))
    axis.tick_params(labelsize=9)
    angle_text = fig.text(0.5, 0.05, "", ha="center", fontsize=13)
    writer = Video(args.output / "orbit.mp4")
    for index, angle in enumerate(np.linspace(-90, 270, 192)):
        axis.view_init(elev=25, azim=angle)
        angle_text.set_text(
            f"Поворот: {angle + 90:.0f}° · показано {len(points)} із {count} точок · "
            "глибина 0.5–30 м"
        )
        writer.frame(fig)
        if index in (0, 64):
            fig.savefig(args.output / f"orbit-preview-{index}.png")
        if index % 48 == 0:
            print(f"Orbit: {index}/192", flush=True)
    writer.close()
    plt.close(fig)


def metrics_clip(args):
    """Створити metrics.mp4 з анімованими MAE/RMSE та таблицею з готового JSON оцінювання."""
    source = json.loads(args.metrics.read_text())
    methods = ("B1", "B2", "M0")
    fig = plt.figure(figsize=(14.4, 9), dpi=100, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(3, 2, 0.5))
    fig.suptitle("Результати збереженого оцінювання · KITTI · 251 test-кадр", fontsize=20)
    charts, bars, targets = [], [], []
    for column, metric, label in ((0, "mae_m", "MAE, м"), (1, "rmse_m", "RMSE, м")):
        axis = fig.add_subplot(grid[0, column])
        values = np.array([source["test"][name][metric] for name in methods])
        containers = axis.bar(methods, np.zeros(3), color=("#888888", "#bbbbbb", "#2369a1"))
        axis.set(ylabel=label, ylim=(0, np.max(values) * 1.2), title=f"{label} · менше – краще")
        charts.append(axis)
        bars.append(containers)
        targets.append(values)
    table_axis = fig.add_subplot(grid[1, :])
    table_axis.set_axis_off()
    cells = [
        [
            name,
            *(
                f"{source[split][name][metric]:.6f}"
                for split, metric in (
                    ("dev", "mae_m"),
                    ("dev", "rmse_m"),
                    ("test", "mae_m"),
                    ("test", "rmse_m"),
                )
            ),
        ]
        for name in methods
    ]
    table = table_axis.table(
        cellText=cells,
        colLabels=("Метод", "Dev MAE, м", "Dev RMSE, м", "Test MAE, м", "Test RMSE, м"),
        cellLoc="center",
        loc="center",
        bbox=(0.05, 0.1, 0.9, 0.8),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (row, _), cell in table.get_celld().items():
        if row == 3:
            cell.set_facecolor("#dfedf8")
            cell.get_text().set_weight("bold")
    note = fig.add_subplot(grid[2, :])
    note.set_axis_off()
    gain = (1 - np.float64(source["test"]["M0"]["mae_m"]) / source["test"]["B2"]["mae_m"]) * 100
    note.text(
        0.5,
        0.7,
        f"M0: test MAE {source['test']['M0']['mae_m']:.6f} м · "
        f"зменшення MAE відносно B2: {gain:.2f}%",
        ha="center",
        fontsize=15,
    )
    note.text(
        0.5,
        0.2,
        "B1 – найближчий сусід; B2 – лінійна інтерполяція; M0 – CNN (RGB + LiDAR). "
        "Метрики на масці доповнення.",
        ha="center",
        fontsize=11,
    )
    labels = []
    writer = Video(args.output / "metrics.mp4")
    for index in range(192):
        progress = np.clip(index / 72, 0, 1)
        for containers, values in zip(bars, targets, strict=True):
            for bar, value in zip(containers, values, strict=True):
                bar.set_height(value * progress)
        if index == 72:
            for axis, containers, values in zip(charts, bars, targets, strict=True):
                labels.extend(
                    axis.bar_label(
                        containers, labels=[f"{value:.4f}" for value in values], padding=4
                    )
                )
        for (row, _), cell in table.get_celld().items():
            alpha = float(np.clip((index - 24 - row * 12) / 12, 0, 1))
            cell.set_alpha(alpha)
            cell.get_text().set_alpha(alpha)
        writer.frame(fig)
    writer.close()
    plt.close(fig)
    print("Metrics animation complete", flush=True)


def duration(path):
    """Отримати тривалість відеофайлу path у секундах через ffprobe."""
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        text=True,
    )
    return float(json.loads(result)["format"]["duration"])


def main():
    """Зрендерити вибрані фрагменти CLI або змонтувати їх зі справжнім записом термінала й записати
    походження.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/demo-sequence"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/video-sequence"))
    parser.add_argument("--metrics", type=Path, default=Path("report/results-source.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/video-final"))
    parser.add_argument(
        "--part", choices=("all", "sequence", "orbit", "metrics", "join"), default="all"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12})
    spec = json.loads((args.input / "sequence.json").read_text())
    for name, function in (("sequence", sequence_clip), ("orbit", orbit_clip)):
        if args.part in ("all", name):
            function(args, spec)
    if args.part in ("all", "metrics"):
        metrics_clip(args)
    if args.part in ("all", "join"):
        segments = [
            args.output / "recording/terminal.mp4",
            *(args.output / f"{name}.mp4" for name in ("sequence", "orbit", "metrics")),
        ]
        durations = [duration(path) for path in segments]
        temporary = args.output / "demonstration.partial.mp4"
        listing = args.output / "segments.txt"
        listing.write_text("".join(f"file '{p.resolve()}'\n" for p in segments))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
        )
        if not np.isclose(duration(temporary), np.sum(durations), atol=0.1):
            raise ValueError("Joined video has an incomplete duration")
        temporary.replace(args.output / "demonstration.mp4")
        evidence = {
            "segments_seconds": durations,
            "frame_rate": 24,
            "parts": [
                "actual terminal and CUDA inference",
                f"{len(spec['frames'])} consecutive input/prediction frames at 10 fps",
                "360-degree orbit of actual point cloud",
                "saved test metrics",
            ],
            "sources_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    args.input / "sequence.json",
                    args.predictions / "summary.json",
                    args.metrics,
                    args.output / "orbit-cloud.ply",
                )
            },
            "orbit_depth_range_m": [0.5, 30],
            "full_ply_depth_range_m": [0.5, 80],
            "voiceover": False,
            "training_executed": False,
        }
        (args.output / "video-source.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
