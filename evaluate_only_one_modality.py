from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from q2.config import load_config, resolve_output_dir
from q2.data import (
    FeatureNormalizer,
    MoseiDataset,
    load_aligned_pickle,
    make_loader,
    move_batch,
)
from q2.metrics import all_metrics, calibrated_class_prediction, format_metrics
from q2.model import build_model


MODALITY_NAMES = ("text", "audio", "vision")
SCENARIOS = (
    ("only_text", 0),
    ("only_audio", 1),
    ("only_vision", 2),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained model when only one modality is retained."
    )
    parser.add_argument("--config", default="config.autodl.v4.json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-prefix")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def model_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        "text": batch["text"],
        "audio": batch["audio"],
        "vision": batch["vision"],
        "available": batch["available"],
        "valid": batch["valid"],
    }


def retain_only_modality(
    batch: dict[str, Any], retained_modality: int
) -> dict[str, Any]:
    result = dict(batch)
    result["text"] = batch["complete_text"].clone()
    result["audio"] = batch["complete_audio"].clone()
    result["vision"] = batch["complete_vision"].clone()
    result["available"] = batch["complete_available"].clone()
    for modality, name in enumerate(MODALITY_NAMES):
        if modality == retained_modality:
            continue
        result[name].zero_()
        result["available"][:, :, modality] = False
    return result


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    retained_modality: int | None,
    decision_rule: dict[str, float] | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    truths: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    regression_truths: list[np.ndarray] = []
    regression_predictions: list[np.ndarray] = []
    original_available_count = 0
    retained_available_count = 0
    removed_available_count = 0
    valid_modality_slots = 0

    for original_batch in loader:
        batch = move_batch(original_batch, device)
        complete_available = batch["complete_available"]
        valid_modalities = batch["valid"].unsqueeze(-1).expand_as(complete_available)
        complete_observed = complete_available & valid_modalities
        original_available_count += int(complete_observed.sum().item())
        valid_modality_slots += int(valid_modalities.sum().item())

        if retained_modality is not None:
            batch = retain_only_modality(batch, retained_modality)
            retained = batch["available"] & valid_modalities
            retained_available_count += int(retained.sum().item())
            removed_available_count += int(
                (complete_observed & (~batch["available"])).sum().item()
            )
        else:
            retained_available_count += int(complete_observed.sum().item())

        outputs = model(**model_inputs(batch))
        truths.append(batch["classification_label"].cpu().numpy())
        logits.append(outputs["classification_logits"].cpu().numpy())
        regression_truths.append(batch["regression_label"].cpu().numpy())
        regression_predictions.append(outputs["regression_prediction"].cpu().numpy())

    truth = np.concatenate(truths)
    class_logits = np.concatenate(logits)
    regression_truth = np.concatenate(regression_truths)
    regression_prediction = np.concatenate(regression_predictions)
    prediction = calibrated_class_prediction(
        class_logits, regression_prediction, decision_rule
    )
    metrics = all_metrics(
        truth, prediction, regression_truth, regression_prediction
    )
    proportions = {
        "retained_observed_feature_ratio": (
            retained_available_count / original_available_count
            if original_available_count > 0
            else 0.0
        ),
        "removed_observed_feature_ratio": (
            removed_available_count / original_available_count
            if original_available_count > 0
            else 0.0
        ),
        "global_removed_modality_time_ratio": (
            removed_available_count / valid_modality_slots
            if valid_modality_slots > 0
            else 0.0
        ),
    }
    return metrics, proportions


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "scenario",
        "retained_modality",
        "removed_modalities",
        "theoretical_retained_modality_ratio",
        "retained_observed_feature_ratio",
        "removed_observed_feature_ratio",
        "global_removed_modality_time_ratio",
        "accuracy",
        "accuracy_percent",
        "accuracy_retention_percent",
        "accuracy_drop_percentage_points",
        "macro_f1",
        "weighted_f1",
        "mae",
        "pearson",
        "confusion_matrix",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            value = dict(row)
            value["confusion_matrix"] = json.dumps(
                value.get("confusion_matrix", ""), ensure_ascii=False
            )
            writer.writerow({key: value.get(key, "") for key in fieldnames})


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    output_dir = resolve_output_dir(config)
    checkpoint_path = (
        Path(args.checkpoint).resolve()
        if args.checkpoint
        else output_dir / "best_model.pt"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    normalizer = FeatureNormalizer.from_state_dict(checkpoint["normalizer"])
    decision_rule = checkpoint.get("decision_rule")

    data = load_aligned_pickle(config["data"]["aligned_pkl"])
    dataset = MoseiDataset(
        data["test"],
        normalizer,
        training=False,
        augmentation={"enabled": False},
    )
    loader = make_loader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test samples: {len(dataset)}")

    complete_metrics, complete_proportions = evaluate(
        model, loader, device, None, decision_rule
    )
    complete_accuracy = float(complete_metrics["accuracy"])
    complete_record: dict[str, Any] = {
        "scenario": "complete",
        "retained_modality": "text+audio+vision",
        "removed_modalities": "none",
        "theoretical_retained_modality_ratio": 1.0,
        **complete_proportions,
        **complete_metrics,
        "accuracy_percent": 100.0 * complete_accuracy,
        "accuracy_retention_percent": 100.0,
        "accuracy_drop_percentage_points": 0.0,
    }
    records = [complete_record]
    print("\n" + format_metrics("complete", complete_metrics))

    for scenario, retained_modality in SCENARIOS:
        metrics, proportions = evaluate(
            model, loader, device, retained_modality, decision_rule
        )
        retained_name = MODALITY_NAMES[retained_modality]
        removed_names = "+".join(
            name for index, name in enumerate(MODALITY_NAMES) if index != retained_modality
        )
        record: dict[str, Any] = {
            "scenario": scenario,
            "retained_modality": retained_name,
            "removed_modalities": removed_names,
            "theoretical_retained_modality_ratio": 1.0 / 3.0,
            **proportions,
            **metrics,
            "accuracy_percent": 100.0 * float(metrics["accuracy"]),
            "accuracy_retention_percent": (
                100.0 * float(metrics["accuracy"]) / complete_accuracy
                if complete_accuracy > 0.0
                else 0.0
            ),
            "accuracy_drop_percentage_points": 100.0
            * (complete_accuracy - float(metrics["accuracy"])),
        }
        records.append(record)
        print("\n" + format_metrics(scenario, metrics))
        print(
            f"  retained={retained_name} | removed={removed_names} | "
            f"retained_features={100.0 * proportions['retained_observed_feature_ratio']:.2f}% | "
            f"removed_features={100.0 * proportions['removed_observed_feature_ratio']:.2f}% | "
            f"accuracy_retention={record['accuracy_retention_percent']:.2f}% | "
            f"accuracy_drop={record['accuracy_drop_percentage_points']:.2f} pp"
        )

    prefix = (
        Path(args.output_prefix).resolve()
        if args.output_prefix
        else output_dir / "only_one_modality_experiments"
    )
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")
    save_csv(csv_path, records)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "complete": complete_record,
                "only_one_modality": records[1:],
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nCSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
