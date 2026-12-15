"""Add the completed dev experiment to the HF model card, preserving the original test report."""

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
        raise ValueError("Evaluation differs from the completed report")
    evaluated = json.loads(evaluation.read_text())
    if evaluated["split"] != "dev":
        raise ValueError("Expected dev evaluation")
    if any(
        item["epochs"] != plan["config"]["epochs"] for item in result["selection_audit"].values()
    ):
        raise ValueError("Incomplete training")
    store = load_store(storage_config)
    existing = Path(hf_hub_download(store.repo_id, "README.md", token=False)).read_text()
    heading = "Контрольоване донавчання RGB"
    existing = re.sub(rf"\n## {heading}\n.*?(?=\n## |\Z)", "", existing, flags=re.S)
    section = [
        f"## {heading}",
        "",
        f"Експеримент на {len(evaluated['frames'])} кадрах dev. Початкові ваги — з власної M1.",
        "У M0 початкові ваги RGB нульові, а depth/mask і наступні шари скопійовані.",
        f"Додаткових епох на варіант: {plan['config']['epochs']}. Adam і scheduler — нові.",
        "Архітектура залишилася тією самою. Це донавчання, не випадкова ініціалізація.",
        "",
        "| Варіант | Dev held MAE (м) |",
        "|---|---:|",
    ]
    labels = {
        "original_M0": "Початкова M0",
        "original_M1": "Початкова M1",
        "continued_M0": "Донавчена M0",
        "continued_M1": "Донавчена M1",
    }
    section += [
        f"| {label} | {result['scores_mae_m'][name]:.6f} |" for name, label in labels.items()
    ]
    section += [
        "",
        "Найкращі епохи обрано за dev MAE. Початкова M1 залишається базою порівняння.",
        "Це один seed та одна dev-поїздка; загальна чи статистична перевага не доведена.",
        "Test у цьому циклі не оцінювався; наведені вище test-метрики належать початковим моделям.",
        "SC-K залишається відкритим і не підтверджується поліпшенням MAE.",
        "",
        f"[План і результат](https://huggingface.co/{store.repo_id}/tree/main/experiments/{run.name}),",
        f"[ваги й походження](https://huggingface.co/{store.repo_id}/tree/main/runs/{run.name}),",
        f"[метрики dev](https://huggingface.co/{store.repo_id}/tree/main/evaluations/{run.name}-dev).",
        "",
    ]
    card = run / "model-card.md"
    card.write_text(existing.rstrip() + "\n\n" + "\n".join(section))
    store.publish_card(card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="outputs/kitti-rgb-control")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    args = parser.parse_args()
    publish(args.run, args.storage_config)
