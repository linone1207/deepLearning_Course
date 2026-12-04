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
    make_deterministic_missing_view,
    make_loader,
    move_batch,
)
from q2.metrics import all_metrics, calibrated_class_prediction, format_metrics
from q2.model import build_model


MODALITY_NAMES = ("text", "audio", "vision")
SCENARIOS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("single", "text_missing", (0,)),
    ("single", "audio_missing", (1,)),
    ("single", "vision_missing", (2,)),
    ("double", "text_audio_missing", (0, 1)),
    ("double", "text_vision_missing", (0, 2)),
    ("double", "audio_vision_missing", (1, 2)),
    ("all", "text_audio_vision_missing", (0, 1, 2)),
)
METRIC_KEYS = ("accuracy", "macro_f1", "weighted_f1", "mae", "pearson")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate single-, double-, and all-modality local missing scenarios "
            "without changing the training experiment."
        )
    )
    parser.add_argument("--config", default="config.autodl.v4.json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.30,
        help="Contiguous local missing ratio inside each selected modality.",
    )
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


@torch.inference_mode()
def evaluate_scenario(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    modalities: tuple[int, ...] | None,
    ratio: float,
    decision_rule: dict[str, float] | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    truths: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    regression_truths: list[np.ndarray] = []
    regression_predictions: list[np.ndarray] = []
    newly_missing_count = 0
    selected_available_count = 0
    all_valid_modality_slots = 0

    for original_batch in loader:
        batch = move_batch(original_batch, device)
        if modalities is not None:
            batch = make_deterministic_missing_view(batch, modalities, ratio)
            selected = torch.zeros_like(batch["available"])
            selected[:, :, list(modalities)] = True
            valid_modalities = batch["valid"].unsqueeze(-1).expand_as(selected)
            eligible = batch["complete_available"] & valid_modalities & selected
            newly_missing = eligible & (~batch["available"])
            newly_missing_count += int(newly_missing.sum().item())
            selected_available_count += int(eligible.sum().item())
            all_valid_modality_slots += int(valid_modalities.sum().item())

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
        "selected_span_missing_ratio": (
            newly_missing_count / selected_available_count
            if selected_available_count > 0
            else 0.0
        ),
        "global_new_missing_ratio": (
            newly_missing_count / all_valid_modality_slots
            if all_valid_modality_slots > 0
            else 0.0
        ),
    }
    return metrics, proportions


def group_average(
    group: str,
    records: list[dict[str, Any]],
    complete_accuracy: float,
) -> dict[str, Any]:
    selected = [record for record in records if record["group"] == group]
    result: dict[str, Any] = {
        "record_type": "group_average",
        "group": group,
        "scenario": f"{group}_average",
        "modalities": "average",
        "missing_modality_count": int(
            round(np.mean([record["missing_modality_count"] for record in selected]))
        ),
        "requested_span_ratio": float(selected[0]["requested_span_ratio"]),
        "theoretical_global_missing_ratio": float(
            np.mean([record["theoretical_global_missing_ratio"] for record in selected])
        ),
        "selected_span_missing_ratio": float(
            np.mean([record["selected_span_missing_ratio"] for record in selected])
        ),
        "global_new_missing_ratio": float(
            np.mean([record["global_new_missing_ratio"] for record in selected])
        ),
    }
    for key in METRIC_KEYS:
        result[key] = float(np.mean([record[key] for record in selected]))
    result["accuracy_percent"] = 100.0 * result["accuracy"]
    result["accuracy_retention_percent"] = (
        100.0 * result["accuracy"] / complete_accuracy
        if complete_accuracy > 0.0
        else 0.0
    )
    result["accuracy_drop_percentage_points"] = 100.0 * (
        complete_accuracy - result["accuracy"]
    )
    return result


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_type",
        "group",
        "scenario",
        "modalities",
        "missing_modality_count",
        "requested_span_ratio",
        "theoretical_global_missing_ratio",
        "selected_span_missing_ratio",
        "global_new_missing_ratio",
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
    if not 0.0 < args.ratio <= 1.0:
        raise ValueError("--ratio must be in (0, 1]")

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
    print(f"Requested local missing ratio: {100.0 * args.ratio:.2f}%")

    complete_metrics, _ = evaluate_scenario(
        model, loader, device, None, args.ratio, decision_rule
    )
    complete_accuracy = float(complete_metrics["accuracy"])
    complete_record: dict[str, Any] = {
        "record_type": "scenario",
        "group": "complete",
        "scenario": "complete",
        "modalities": "none",
        "missing_modality_count": 0,
        "requested_span_ratio": 0.0,
        "theoretical_global_missing_ratio": 0.0,
        "selected_span_missing_ratio": 0.0,
        "global_new_missing_ratio": 0.0,
        **complete_metrics,
        "accuracy_percent": 100.0 * complete_accuracy,
        "accuracy_retention_percent": 100.0,
        "accuracy_drop_percentage_points": 0.0,
    }
    records = [complete_record]
    print("\n" + format_metrics("complete", complete_metrics))

    for group, scenario, modalities in SCENARIOS:
        metrics, proportions = evaluate_scenario(
            model, loader, device, modalities, args.ratio, decision_rule
        )
        modality_names = "+".join(MODALITY_NAMES[index] for index in modalities)
        record: dict[str, Any] = {
            "record_type": "scenario",
            "group": group,
            "scenario": scenario,
            "modalities": modality_names,
            "missing_modality_count": len(modalities),
            "requested_span_ratio": args.ratio,
            "theoretical_global_missing_ratio": args.ratio * len(modalities) / 3.0,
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
            "  modalities="
            f"{modality_names} | selected_missing={100.0 * proportions['selected_span_missing_ratio']:.2f}% | "
            f"global_missing={100.0 * proportions['global_new_missing_ratio']:.2f}% | "
            f"accuracy_retention={record['accuracy_retention_percent']:.2f}% | "
            f"accuracy_drop={record['accuracy_drop_percentage_points']:.2f} pp"
        )

    summaries = [
        group_average(group, records, complete_accuracy)
        for group in ("single", "double", "all")
    ]
    print("\nGroup averages")
    for summary in summaries:
        print(
            f"{summary['group']}: Accuracy={summary['accuracy']:.6f} "
            f"({summary['accuracy_percent']:.2f}%) | "
            f"Macro-F1={summary['macro_f1']:.6f} | "
            f"retention={summary['accuracy_retention_percent']:.2f}% | "
            f"drop={summary['accuracy_drop_percentage_points']:.2f} pp | "
            f"realized_global_missing={100.0 * summary['global_new_missing_ratio']:.2f}%"
        )

    ratio_tag = int(round(args.ratio * 100))
    prefix = (
        Path(args.output_prefix).resolve()
        if args.output_prefix
        else output_dir / f"missing_group_experiments_{ratio_tag}pct"
    )
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")
    save_csv(csv_path, records + summaries)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "requested_span_ratio": args.ratio,
                "complete": complete_record,
                "scenarios": records[1:],
                "group_averages": summaries,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nCSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
