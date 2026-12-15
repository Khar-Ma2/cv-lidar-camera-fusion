"""Append the completed three-modality development comparison to the HF model card."""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from fusion3d.data.prepare import sha256
from fusion3d.storage import load_store


def publish(run, storage_config):
    run = Path(run)
    result = json.loads((run / "result.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    evaluation = run.parent / f"{run.name}-dev" / "metrics.json"
    if result["test_used"] or result["split"] != "dev":
        raise ValueError("Expected a dev-only experiment")
    if result["evaluation_sha256"] != sha256(evaluation):
        raise ValueError("Evaluation differs from the result")
    evaluated = json.loads(evaluation.read_text())
    if evaluated["split"] != "dev" or evaluated["checkpoints"] != result["checkpoints"]:
        raise ValueError("Evaluation protocol or checkpoints differ")
    if set(result["selection_audit"]) != {"rgb", "m1", "m0"} or any(
        item["epochs"] != plan["config"]["epochs"] for item in result["selection_audit"].values()
    ):
        raise ValueError("Incomplete training")
    scores = result["scores_mae_m"]
    beats_both = all(scores["M0"] < scores[name] for name in ("M1", "RGB"))
    if beats_both != result["fusion_beats_both_on_dev"]:
        raise ValueError("Claim differs from the measured MAE")
    store = load_store(storage_config)
    existing = Path(hf_hub_download(store.repo_id, "README.md", token=False)).read_text()
    heading = "Багатомасштабне злиття: порівняння трьох модальностей"
    existing = re.sub(rf"\n## {heading}\n.*?(?=\n## |\Z)", "", existing, flags=re.S)
    section = [
        f"## {heading}",
        "",
        f"Випадкова ініціалізація, {plan['config']['epochs']} епох на модель, "
        f"однаковий протокол на {len(evaluated['frames'])} кадрах dev.",
        "RGB-only не отримує глибину чи маску. M0 зливає ознаки окремих енкодерів "
        "на чотирьох масштабах; усі моделі мають однакову конфігурацію декодера.",
        "",
        "| Модель | Параметри | Dev held MAE (м) | Dev held RMSE (м) |",
        "|---|---:|---:|---:|",
    ]
    for variant, label in (("rgb", "RGB"), ("m1", "LiDAR"), ("m0", "RGB+LiDAR")):
        values = evaluated["metrics"][variant.upper()]["held"]
        section.append(
            f"| {label} | {plan['parameters'][variant]} | "
            f"{values['mae_m']:.6f} | {values['rmse_m']:.6f} |"
        )
    conclusion = (
        "На цьому dev-розбитті fusion має нижчий MAE, ніж обидва окремі входи."
        if beats_both
        else "Перевага fusion над обома окремими входами за dev MAE не підтвердилася."
    )
    section += [
        "",
        conclusion,
        "Це один seed та одна dev-поїздка, з різною кількістю параметрів. "
        "Загальна або статистична перевага не доведена. Test не оцінювався; "
        "попередні test-метрики належать старій архітектурі. SC-K залишається відкритим.",
        "",
        f"[План](https://huggingface.co/{store.repo_id}/tree/main/experiments/{run.name}) · "
        f"[ваги](https://huggingface.co/{store.repo_id}/tree/main/runs/{run.name}) · "
        f"[dev](https://huggingface.co/{store.repo_id}/tree/main/evaluations/{run.name}-dev).",
        "",
    ]
    card = run / "model-card.md"
    card.write_text(existing.rstrip() + "\n\n" + "\n".join(section))
    store.publish_card(card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="outputs/kitti-multiscale")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    args = parser.parse_args()
    publish(args.run, args.storage_config)
