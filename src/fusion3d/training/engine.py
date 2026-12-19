"""CUDA-навчання з відтворюваною вибіркою епох та відновленням checkpoint."""

import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fusion3d.data.dataset import make_dataset
from fusion3d.evaluation.metrics import DepthMetrics, masked_l1
from fusion3d.model import DepthCompletion
from fusion3d.report.figures import save_training_plot
from fusion3d.training.checkpoint import model_state
from fusion3d.training.initialization import initialize_from_checkpoint
from fusion3d.training.runtime import (
    StopFlag,
    code_digest,
    environment,
    preflight,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_everything,
)
from fusion3d.training.storage import CheckpointStore
from fusion3d.utils.files import sha256, write_json
from fusion3d.utils.tensors import move_batch


@torch.inference_mode()
def evaluate(model, loader, device):
    """Виконати валідацію моделі без градієнтів на loader і device.

    Повертає метрики held для еталонних пікселів без вхідного LiDAR
    та all для всіх еталонних пікселів. Модель переводиться в eval;
    перед наступною епохою навчальний цикл повертає її в train.
    """
    model.eval()
    held, all_valid = DepthMetrics(), DepthMetrics()
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch["image"], batch["sparse"], batch["mask_in"])
        held.update(output, batch["target"], batch["held"])
        all_valid.update(output, batch["target"], batch["mask_t"])
    return {"held": held.result(), "all": all_valid.result()}


def train(config, resume=None, checkpoint_store: CheckpointStore | None = None):
    """Запустити навчання за config з коректною обробкою сигналів зупинки.

    Виконувати лише на віддаленому GPU. resume задає last.pt для
    відновлення; checkpoint_store за наявності резервує результати на HF.
    Усі ваги, журнали та стани записуються в config.output/m0.
    """
    with StopFlag() as stop:
        return _train(config, resume, stop, checkpoint_store)


def _train(config, resume, stop, checkpoint_store=None):
    """Виконати CUDA-цикл Adam із валідацією після кожної епохи.

    Відновлює ваги, оптимізатор, scheduler, генератори й позицію batch
    із resume або створює новий запуск. Зменшує learning rate за cosine
    schedule. best.pt обирається за dev MAE на held; last.pt дозволяє
    продовження. За stop.requested або вичерпання часу зберігає стан
    і завершується між кроками оптимізатора.
    """
    preflight(config)
    device = torch.device("cuda")
    seed_everything(config.seed, config.threads)
    model = DepthCompletion(train_backbone=config.train_backbone).to(device)
    initialization = None
    if config.init_checkpoint:
        initialization = initialize_from_checkpoint(
            model,
            config.init_checkpoint,
            sha256(config.manifest),
            transfer_manifest=config.init_manifest,
            target_manifest=config.manifest,
        )
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=config.learning_rate
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.min_learning_rate
    )
    dataset = make_dataset(config, "fit")
    dev = DataLoader(
        make_dataset(config, "dev"), batch_size=1, num_workers=config.workers, pin_memory=True
    )
    run = Path(config.output) / "m0"
    identity = {
        "config_sha256": config.fingerprint(),
        "code_sha256": code_digest(),
        "manifest_sha256": sha256(config.manifest),
        "variant": "m0",
    }
    if initialization is not None:
        identity["init_checkpoint_sha256"] = initialization["source_checkpoint_sha256"]
    start_epoch, start_batch, best, elapsed = 0, 0, float("inf"), 0.0
    saved_loss, saved_pixels = 0.0, 0
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Resume configuration, variant or dataset differs")
        if Path(resume).resolve().parent != run.resolve():
            raise ValueError("Resume checkpoint must belong to the configured output run")
        model.load_state_dict(model_state(checkpoint["model"]))
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, start_batch = checkpoint["epoch"], checkpoint["next_batch"]
        best, elapsed = checkpoint["best"], checkpoint["elapsed_seconds"]
        saved_loss = checkpoint["partial_loss"]
        saved_pixels = checkpoint["partial_pixels"]
        restore_rng(checkpoint["rng"])
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError(f"Run exists: {run}; use --resume or another output")
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / "config.json", config.to_dict())
        write_json(run / "environment.json", environment())
        write_json(run / "manifest.json", json.loads(Path(config.manifest).read_text()))
        if initialization is not None:
            write_json(run / "initialization.json", initialization)
    started = time.monotonic()
    epoch, next_batch = start_epoch, start_batch
    total_loss, total_pixels = saved_loss, saved_pixels

    def checkpoint_payload():
        """Зібрати ваги, стани оптимізації, RNG та позицію циклу в один словник checkpoint."""
        return {
            "version": 1,
            "identity": identity,
            "config": config.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "next_batch": next_batch,
            "best": best,
            "elapsed_seconds": elapsed + time.monotonic() - started,
            "rng": rng_state(),
            "partial_loss": total_loss,
            "partial_pixels": total_pixels,
        }

    def exhausted():
        """Перевірити загальний ліміт config.max_hours з урахуванням попередніх сесій."""
        return elapsed + time.monotonic() - started >= config.max_hours * 3600

    # Після відновлення прибираємо рядки епох, ще не зафіксованих у checkpoint.
    log = run / "metrics.csv"
    fields = ["epoch", "loss", "dev_mae_m", "dev_rmse_m", "lr", "elapsed_seconds"]
    if resume and log.exists():
        with log.open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if int(row["epoch"]) < start_epoch]
        with log.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for epoch in range(start_epoch, config.epochs):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(config.seed + epoch)
        loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=config.workers,
            pin_memory=True,
        )
        model.train()
        total_loss = saved_loss if epoch == start_epoch else 0.0
        total_pixels = saved_pixels if epoch == start_epoch else 0
        skip = start_batch if epoch == start_epoch else 0
        next_batch = skip
        timing_start = time.monotonic()
        progress = tqdm(loader, desc=f"M0 epoch {epoch + 1}/{config.epochs}")
        for index, batch in enumerate(progress):
            if index < skip:
                continue
            if exhausted() or stop.requested:
                save_checkpoint(run / "last.pt", checkpoint_payload())
                if checkpoint_store is not None:
                    checkpoint_store.sync(run)
                print("Stop requested or time limit reached; last.pt saved", flush=True)
                return
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["image"], batch["sparse"], batch["mask_in"])
            loss = masked_l1(output, batch["target"], batch["mask_t"])
            loss.backward()
            optimizer.step()
            pixels = int(batch["mask_t"].sum().item())
            total_loss += loss.item() * pixels
            total_pixels += pixels
            next_batch = index + 1
            progress.set_postfix(loss=f"{loss.item():.5f}", refresh=False)
            steps = index - skip + 1
            if next_batch % 20 == 0:
                save_checkpoint(run / "last.pt", checkpoint_payload())
            if steps == 20:
                torch.cuda.synchronize()
                seconds = (time.monotonic() - timing_start) / steps
                remaining = len(loader) - index - 1 + (config.epochs - epoch - 1) * len(loader)
                print(
                    f"M0: {seconds:.3f} s/step; "
                    f"training ETA {seconds * remaining / 60:.1f} min"
                    " (excluding validation)",
                    flush=True,
                )
        if stop.requested or exhausted():
            save_checkpoint(run / "last.pt", checkpoint_payload())
            if checkpoint_store is not None:
                checkpoint_store.sync(run)
            print("Stop requested or time limit reached; last.pt saved", flush=True)
            return
        validation = evaluate(model, dev, device)
        score = validation["held"]["mae_m"]
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        epoch += 1
        next_batch = 0
        improved = score < best
        best = min(best, score)
        epoch_loss = total_loss / total_pixels if total_pixels else ""
        total_loss, total_pixels = 0.0, 0
        payload = checkpoint_payload()
        if improved:
            save_checkpoint(run / "best.pt", payload)
        row = {
            "epoch": epoch - 1,
            "loss": epoch_loss,
            "dev_mae_m": score,
            "dev_rmse_m": validation["held"]["rmse_m"],
            "lr": learning_rate,
            "elapsed_seconds": payload["elapsed_seconds"],
        }
        with log.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        save_checkpoint(run / "last.pt", payload)
        save_training_plot(log, run / "learning_curves.png")
        if checkpoint_store is not None:
            checkpoint_store.sync(run)
        print(f"M0 epoch {epoch}/{config.epochs}: dev MAE {score:.4f} m", flush=True)
