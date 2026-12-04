from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

from q2.config import load_config, resolve_output_dir
from q2.data import FeatureNormalizer, observed_rows, valid_mask_from_text_bert
from q2.metrics import CLASS_NAMES, calibrated_class_prediction
from q2.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict all aligned Attachment 3 files.")
    parser.add_argument("--config", default="config.example.json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def load_attachment3(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if "test" in value:
        value = value["test"]
    required = {"text_bert", "audio", "vision"}
    missing = required - set(value)
    if missing:
        raise KeyError(f"{path.name} is missing fields: {sorted(missing)}")
    return value


@torch.inference_mode()
def bert_features(
    text_bert: np.ndarray,
    model: AutoModel,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    results: list[np.ndarray] = []
    for start in range(0, len(text_bert), batch_size):
        values = torch.as_tensor(
            text_bert[start : start + batch_size], dtype=torch.long, device=device
        )
        outputs = model(
            input_ids=values[:, 0],
            attention_mask=values[:, 1],
            token_type_ids=values[:, 2],
            return_dict=True,
        )
        results.append(outputs.last_hidden_state.cpu().numpy().astype(np.float32))
    return np.concatenate(results, axis=0)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    output_dir = resolve_output_dir(config)
    checkpoint_path = (
        Path(args.checkpoint).resolve()
        if args.checkpoint
        else (
            output_dir / "best_accuracy.pt"
            if (output_dir / "best_accuracy.pt").exists()
            else output_dir / "best_model.pt"
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = FeatureNormalizer.from_state_dict(checkpoint["normalizer"])

    attachment3_dir = Path(config["data"]["attachment3_dir"])
    files = sorted(attachment3_dir.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"No PKL files found in {attachment3_dir}")

    records = [load_attachment3(path) for path in files]
    text_bert = np.concatenate(
        [np.asarray(record["text_bert"]) for record in records], axis=0
    )
    audio = np.concatenate([np.asarray(record["audio"]) for record in records], axis=0)
    vision = np.concatenate([np.asarray(record["vision"]) for record in records], axis=0)

    print(f"Loading local BERT model: {config['data']['bert_model']}")
    bert = AutoModel.from_pretrained(
        config["data"]["bert_model"],
        local_files_only=bool(config["data"].get("bert_local_files_only", True)),
    ).to(device)
    bert.eval()
    text = bert_features(
        text_bert,
        bert,
        device,
        batch_size=int(config["training"]["batch_size"]),
    )
    del bert
    if device.type == "cuda":
        torch.cuda.empty_cache()

    prepared: list[dict[str, torch.Tensor]] = []
    for index in range(len(files)):
        valid = valid_mask_from_text_bert(text_bert[index])
        text_available = observed_rows(text[index], valid)
        audio_available = observed_rows(audio[index], valid)
        vision_available = observed_rows(vision[index], valid)
        audio_value = normalizer.transform("audio", audio[index], audio_available)
        vision_value = normalizer.transform("vision", vision[index], vision_available)
        text_value = text[index].copy()
        text_value[~text_available] = 0.0
        prepared.append(
            {
                "text": torch.from_numpy(text_value),
                "audio": torch.from_numpy(audio_value),
                "vision": torch.from_numpy(vision_value),
                "available": torch.from_numpy(
                    np.stack(
                        [text_available, audio_available, vision_available], axis=-1
                    )
                ),
                "valid": torch.from_numpy(valid),
            }
        )

    rows: list[dict[str, Any]] = []
    batch_size = int(config["training"]["batch_size"])
    with torch.inference_mode():
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            batch = {
                key: torch.stack([item[key] for item in chunk]).to(device)
                for key in ("text", "audio", "vision", "available", "valid")
            }
            outputs = model(**batch)
            probabilities = torch.softmax(outputs["classification_logits"], dim=-1)
            predictions = calibrated_class_prediction(
                outputs["classification_logits"].detach().cpu().numpy(),
                outputs["regression_prediction"].detach().cpu().numpy(),
                checkpoint.get("decision_rule"),
            )
            router = outputs.get("router_weights")
            for offset in range(len(chunk)):
                file_index = start + offset
                probability = probabilities[offset].cpu().numpy()
                prediction = int(predictions[offset])
                available = batch["available"][offset]
                valid = batch["valid"][offset]
                valid_count = max(int(valid.sum()), 1)
                missing_rates = (
                    ((~available) & valid.unsqueeze(-1)).sum(dim=0).float()
                    / valid_count
                ).cpu().numpy()
                row: dict[str, Any] = {
                    "sample_id": files[file_index].stem,
                    "predicted_label": CLASS_NAMES[prediction],
                    "predicted_class_index": prediction,
                    "predicted_intensity": float(
                        outputs["regression_prediction"][offset].cpu()
                    ),
                    "prob_negative": float(probability[0]),
                    "prob_neutral": float(probability[1]),
                    "prob_positive": float(probability[2]),
                    "text_missing_rate": float(missing_rates[0]),
                    "audio_missing_rate": float(missing_rates[1]),
                    "vision_missing_rate": float(missing_rates[2]),
                }
                if router is not None:
                    mean_router = router[offset][valid].mean(dim=0).cpu().numpy()
                    for expert_index, weight in enumerate(mean_router):
                        row[f"expert_{expert_index}_weight"] = float(weight)
                reliability = outputs.get("reliability")
                if reliability is not None:
                    mean_reliability = reliability[offset][valid].mean(dim=0).cpu().numpy()
                    for modality_index, name in enumerate(("text", "audio", "vision")):
                        row[f"{name}_reliability"] = float(
                            mean_reliability[modality_index]
                        )
                rows.append(row)

    output_path = (
        Path(args.output).resolve()
        if args.output
        else output_dir / "attachment3_predictions.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_path.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    print(f"Predicted {len(rows)} unlabeled Attachment 3 samples.")
    print("Attachment 3 has no labels, so Accuracy/F1/MAE/Pearson cannot be computed.")
    for row in rows:
        print(
            f"{row['sample_id']}: {row['predicted_label']} | "
            f"intensity={row['predicted_intensity']:.6f}"
        )
    print(f"CSV: {output_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
