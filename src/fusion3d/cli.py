"""Command-line entry points; training is an explicit CUDA-only operation."""

import argparse
import json

from fusion3d.config import load_config
from fusion3d.data.dataset import inspect_manifest
from fusion3d.data.prepare import download, import_real, prepare_d1


def parser():
    root = argparse.ArgumentParser(prog="fusion3d")
    commands = root.add_subparsers(dest="command", required=True)
    bundle = commands.add_parser("bundle")
    bundle.add_argument("--config", default="configs/development.toml")
    bundle.add_argument("--output", default="outputs/fusion3d-vps.tar.gz")
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    fetch = data.add_parser("download")
    fetch.add_argument("--output", default="data/raw")
    fetch.add_argument("--revision", default="refs/convert/parquet")
    prepare = data.add_parser("prepare")
    prepare.add_argument("--source", default="data/raw")
    prepare.add_argument("--output", default="data/prepared")
    index = data.add_parser("index-kitti")
    index.add_argument("--depth-root", required=True)
    index.add_argument("--raw-root", required=True)
    index.add_argument("--splits", required=True)
    index.add_argument("--output", required=True)
    index.add_argument("--camera", choices=["02", "03"], default="02")
    index.add_argument("--limit-per-drive", type=int)
    real = data.add_parser("import-real")
    real.add_argument("--index", required=True)
    real.add_argument("--output", default="data/prepared-real")
    selection = data.add_parser("prepare-kitti-selection")
    selection.add_argument("--config", default="configs/kitti-selection-source.toml")
    inspect = data.add_parser("inspect")
    inspect.add_argument("--manifest", default="data/prepared/manifest.json")
    accept = data.add_parser("accept-calibration")
    accept.add_argument("--manifest", required=True)
    accept.add_argument("--report", required=True)
    accept.add_argument("--review-note", required=True)
    accept.add_argument("--output", help="Record review separately without modifying the manifest")
    template = data.add_parser("evidence-template")
    template.add_argument("--manifest", default="data/prepared/manifest.json")
    template.add_argument("--output", default="data/evidence.json")
    geometry = commands.add_parser("geometry").add_subparsers(dest="action", required=True)
    projection = geometry.add_parser("check")
    projection.add_argument("--image", required=True)
    projection.add_argument("--velodyne", required=True)
    projection.add_argument("--camera-calibration", required=True)
    projection.add_argument("--lidar-calibration", required=True)
    projection.add_argument("--camera", choices=["00", "01", "02", "03"], default="02")
    projection.add_argument("--crop", type=int, nargs=2, default=[0, 0], metavar=("LEFT", "TOP"))
    projection.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    projection.add_argument("--output", required=True)
    projection.add_argument("--manifest")
    projection.add_argument("--frame-id")
    target = commands.add_parser("export-target")
    target.add_argument("--manifest", default="data/prepared/manifest.json")
    target.add_argument("--split", choices=["fit", "dev", "test"], default="dev")
    target.add_argument("--frame", default="0")
    target.add_argument("--output", required=True)
    target.add_argument("--calibration-review")
    inference = commands.add_parser("infer", help="Прогноз і 3D-експорт одного кадру")
    inference.add_argument("--ckpt", required=True, help="Checkpoint моделі (.pt)")
    inference.add_argument(
        "--manifest", help="Manifest даних; типово шлях із checkpoint, SHA-256 має збігатися"
    )
    inference.add_argument(
        "--split",
        choices=["fit", "dev", "test"],
        default="test",
        help="Піднабір кадрів (типово: test)",
    )
    inference.add_argument(
        "--frame", default="0", help="Індекс із нуля у split або повний ID кадру (типово: 0)"
    )
    inference.add_argument("--output", required=True, help="Каталог PNG/NPY/PLY і scene.json")
    inference.add_argument(
        "--calibration-review", help="Зовнішній запис прийнятої перевірки калібрування"
    )
    visual = commands.add_parser("viz", help="Побудувати види збереженої PLY-хмари")
    visual.add_argument("--run", required=True, help="Каталог результатів із cloud.ply")
    visual.add_argument(
        "--interactive",
        action="store_true",
        help="Додатково відкрити Open3D-вікно; потрібні sync-viewer і графічне середовище",
    )
    check = commands.add_parser("preflight")
    check.add_argument("--config", default="configs/default.toml")
    check.add_argument("--data-only", action="store_true")
    check.add_argument("--check-model", action="store_true")
    training = commands.add_parser("train")
    training.add_argument("--config", default="configs/default.toml")
    training.add_argument("--variant", choices=["m0", "m1", "rgb"], required=True)
    training.add_argument("--resume")
    training.add_argument("--storage-config")
    publish = commands.add_parser("publish")
    publish.add_argument("--run", required=True)
    publish.add_argument("--storage-config", default="configs/huggingface.toml")
    publish.add_argument("--model-card")
    publish_evaluation = commands.add_parser("publish-eval")
    publish_evaluation.add_argument("--run", required=True)
    publish_evaluation.add_argument("--storage-config", default="configs/huggingface.toml")
    publish_evaluation.add_argument("--model-card")
    publish_geometry = commands.add_parser("publish-geometry")
    publish_geometry.add_argument("--run", required=True)
    publish_geometry.add_argument("--storage-config", default="configs/huggingface.toml")
    preview = commands.add_parser("preview-scenes")
    preview.add_argument("--ckpt-m0", required=True)
    preview.add_argument("--ckpt-m1", required=True)
    preview.add_argument("--manifest", required=True)
    preview.add_argument("--geometry-report", required=True)
    preview.add_argument("--output", required=True)
    publish_scenes = commands.add_parser("publish-scenes")
    publish_scenes.add_argument("--run", required=True)
    publish_scenes.add_argument("--storage-config", default="configs/huggingface.toml")
    restore = commands.add_parser("restore")
    restore.add_argument("--run", required=True)
    restore.add_argument("--storage-config", default="configs/huggingface.toml")
    baselines = commands.add_parser("eval-baselines")
    baselines.add_argument("--config", default="configs/development.toml")
    baselines.add_argument("--split", choices=["dev", "test"], default="dev")
    baselines.add_argument("--output", required=True)
    baselines.add_argument("--limit", type=int)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("--ckpt-m0", required=True)
    evaluation.add_argument("--ckpt-m1", required=True)
    evaluation.add_argument("--split", choices=["dev", "test"], default="dev")
    evaluation.add_argument("--output", default="outputs/eval")
    evaluation.add_argument("--manifest")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "bundle":
            from fusion3d.bundle import create_bundle

            print(json.dumps(create_bundle(args.config, args.output), indent=2))
        elif args.command == "data":
            if args.action == "download":
                download(args.output, args.revision)
            elif args.action == "accept-calibration":
                from fusion3d.geometry.checks import accept_calibration, record_calibration_review

                if args.output:
                    record_calibration_review(
                        args.manifest, args.report, args.review_note, args.output
                    )
                else:
                    accept_calibration(args.manifest, args.report, args.review_note)
            elif args.action == "evidence-template":
                from fusion3d.geometry.checks import evidence_template

                evidence_template(args.manifest, args.output)
            elif args.action == "index-kitti":
                from fusion3d.data.kitti_index import index_kitti

                result = index_kitti(
                    args.depth_root,
                    args.raw_root,
                    args.splits,
                    args.output,
                    camera=args.camera,
                    limit_per_drive=args.limit_per_drive,
                )
                print(f"Indexed {len(result['frames'])} matched KITTI frames")
            elif args.action == "import-real":
                manifest = import_real(args.index, args.output)
                print(f"Prepared {len(manifest['frames'])} real-LiDAR frames")
            elif args.action == "prepare-kitti-selection":
                from fusion3d.data.kitti_selection import prepare_from_config

                manifest = prepare_from_config(args.config)
                print(f"Prepared {len(manifest['frames'])} official KITTI selection frames")
            elif args.action == "prepare":
                manifest = prepare_d1(args.source, args.output)
                print(
                    f"Prepared {len(manifest['frames'])} frames; "
                    f"removed {manifest['duplicates_removed']} duplicates"
                )
            else:
                print(json.dumps(inspect_manifest(args.manifest), indent=2))
        elif args.command == "geometry":
            from fusion3d.geometry.checks import check_geometry

            report = check_geometry(
                args.image,
                args.velodyne,
                args.camera_calibration,
                args.lidar_calibration,
                args.output,
                camera=args.camera,
                crop=args.crop,
                size=args.size,
                manifest_path=args.manifest,
                frame_id=args.frame_id,
            )
            print(json.dumps(report, indent=2))
        elif args.command == "export-target":
            from fusion3d.inference import export_target

            export_target(
                args.manifest, args.split, args.frame, args.output, args.calibration_review
            )
        elif args.command == "infer":
            from fusion3d.inference import infer

            infer(
                args.ckpt,
                args.split,
                args.frame,
                args.output,
                args.manifest,
                args.calibration_review,
            )
        elif args.command == "viz":
            from fusion3d.viz.render import view_scene

            view_scene(args.run, args.interactive)
        elif args.command == "preflight":
            from fusion3d.training.runtime import environment, preflight

            preflight(load_config(args.config), gpu=not args.data_only)
            result = {"environment": environment()}
            if args.check_model:
                from fusion3d.training.runtime import check_model_inputs

                result["forward_checks"] = check_model_inputs(load_config(args.config))
            print(json.dumps(result, indent=2))
        elif args.command == "train":
            from fusion3d.storage import load_store
            from fusion3d.training.engine import train

            store = load_store(args.storage_config) if args.storage_config else None
            train(load_config(args.config), args.variant, args.resume, store)
        elif args.command == "publish":
            from pathlib import Path

            from fusion3d.storage import load_store

            store = load_store(args.storage_config)
            store.sync(Path(args.run))
            if args.model_card:
                store.publish_card(args.model_card)
        elif args.command == "preview-scenes":
            from fusion3d.scene_comparison import preview_scenes

            preview_scenes(
                args.ckpt_m0, args.ckpt_m1, args.manifest, args.geometry_report, args.output
            )
        elif args.command in {"publish-eval", "restore", "publish-geometry", "publish-scenes"}:
            from pathlib import Path

            from fusion3d.storage import load_store

            store = load_store(args.storage_config)
            if args.command == "restore":
                store.restore(Path(args.run))
            elif args.command == "publish-geometry":
                store.publish_geometry(Path(args.run))
            elif args.command == "publish-scenes":
                store.publish_scenes(Path(args.run))
            else:
                store.publish_evaluation(Path(args.run))
                if args.model_card:
                    store.publish_card(args.model_card)
        elif args.command == "eval-baselines":
            from fusion3d.training.evaluation import compare_baselines

            config = load_config(args.config)
            import torch

            torch.set_num_threads(config.threads)
            compare_baselines(config, args.split, args.output, args.limit)
        elif args.command == "eval":
            from fusion3d.training.evaluation import compare

            compare(args.ckpt_m0, args.ckpt_m1, args.split, args.output, args.manifest)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        raise SystemExit(f"fusion3d: {error}") from error


if __name__ == "__main__":
    main()
