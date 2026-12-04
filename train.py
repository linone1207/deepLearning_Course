from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from q2.config import load_config, resolve_output_dir, smoke_config
from q2.data import (
    FeatureNormalizer,
    MoseiDataset,
    load_aligned_pickle,
    make_deterministic_missing_view,
    make_loader,
    move_batch,
)
from q2.metrics import (
    all_metrics,
    calibrated_class_prediction,
    format_metrics,
    search_decision_rule,
)
from q2.model import build_model


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Question 2 robust multimodal sentiment model."
    )
    parser.add_argument("--config", default="config.example.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--use-lstm", type=parse_bool)
    parser.add_argument("--use-moe", type=parse_bool)
    parser.add_argument(
        "--use-moe-balance-loss",
        type=parse_bool,
        help=(
            "Override training.enable_moe_balance_loss. The loss is still "
            "reported when disabled, but it is not added to the objective."
        ),
    )
    parser.add_argument(
        "--moe-balance-weight",
        type=float,
        help="Override training.moe_balance_weight for hyperparameter sweeps.",
    )
    parser.add_argument(
        "--moe-route-weight",
        type=float,
        help="Override training.moe_route_weight for hyperparameter sweeps.",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def model_inputs(batch: dict[str, Any], complete: bool = False) -> dict[str, torch.Tensor]:
    prefix = "complete_" if complete else ""
    return {
        "text": batch[f"{prefix}text"],
        "audio": batch[f"{prefix}audio"],
        "vision": batch[f"{prefix}vision"],
        "available": batch[f"{prefix}available"],
        "valid": batch["valid"],
    }


def task_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    class_weights: torch.Tensor,
    training_config: dict[str, Any],
) -> torch.Tensor:
    logits = outputs["classification_logits"]
    labels = batch["classification_label"]
    per_sample = F.cross_entropy(
        logits,
        labels,
        weight=class_weights,
        label_smoothing=float(training_config.get("label_smoothing", 0.0)),
        reduction="none",
    )
    focal_gamma = float(training_config.get("focal_gamma", 0.0))
    if focal_gamma > 0.0:
        target_probability = torch.softmax(logits, dim=-1).gather(
            1, labels[:, None]
        ).squeeze(1)
        per_sample = (1.0 - target_probability).pow(focal_gamma) * per_sample
    classification = per_sample.mean()
    regression = F.huber_loss(
        outputs["regression_prediction"], batch["regression_label"], delta=1.0
    )
    loss = (
        float(training_config["classification_weight"]) * classification
        + float(training_config["regression_weight"]) * regression
    )
    if "prototype_logits" in outputs:
        loss = loss + float(
            training_config.get("prototype_loss_weight", 0.0)
        ) * F.cross_entropy(outputs["prototype_logits"], labels)
    return loss


def consistency_loss(
    augmented: dict[str, torch.Tensor], complete: dict[str, torch.Tensor]
) -> torch.Tensor:
    teacher_probability = torch.softmax(
        complete["classification_logits"].detach(), dim=-1
    )
    classification = F.kl_div(
        torch.log_softmax(augmented["classification_logits"], dim=-1),
        teacher_probability,
        reduction="batchmean",
    )
    regression = F.mse_loss(
        augmented["regression_prediction"],
        complete["regression_prediction"].detach(),
    )
    feature = augmented["classification_logits"].new_zeros(())
    if "pooled_features" in augmented and "pooled_features" in complete:
        feature = (
            1.0
            - F.cosine_similarity(
                augmented["pooled_features"],
                complete["pooled_features"].detach(),
                dim=-1,
            ).mean()
        )
    return classification + regression + 0.25 * feature


def imputation_reconstruction_loss(
    augmented: dict[str, torch.Tensor],
    complete: dict[str, torch.Tensor],
    batch: dict[str, Any],
) -> torch.Tensor:
    if "imputed_modalities" not in augmented or "encoded_modalities" not in complete:
        return augmented["classification_logits"].new_zeros(())
    artificial_missing = (
        batch["complete_available"]
        & (~batch["available"])
        & batch["valid"].unsqueeze(-1)
    )
    if not artificial_missing.any():
        return augmented["classification_logits"].new_zeros(())
    prediction = augmented["imputed_modalities"][artificial_missing]
    target = complete["encoded_modalities"].detach()[artificial_missing]
    robust_distance = F.smooth_l1_loss(prediction, target, beta=0.5)
    cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    return robust_distance + 0.25 * cosine


def cross_task_consistency_loss(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    probability = torch.softmax(outputs["classification_logits"], dim=-1)
    class_polarity = probability[:, 2] - probability[:, 0]
    regression_polarity = torch.tanh(outputs["regression_prediction"])
    return F.smooth_l1_loss(class_polarity, regression_polarity)


def correlation_distillation_loss(
    augmented: dict[str, torch.Tensor], complete: dict[str, torch.Tensor]
) -> torch.Tensor:
    if "unimodal_features" not in augmented or "unimodal_features" not in complete:
        return augmented["classification_logits"].new_zeros(())
    student = F.normalize(augmented["unimodal_features"], dim=-1)
    teacher = F.normalize(complete["unimodal_features"].detach(), dim=-1)
    student_correlation = torch.matmul(student, student.transpose(-1, -2))
    teacher_correlation = torch.matmul(teacher, teacher.transpose(-1, -2))
    return F.smooth_l1_loss(student_correlation, teacher_correlation)


def reliability_supervision_loss(
    augmented: dict[str, torch.Tensor],
    complete: dict[str, torch.Tensor],
    batch: dict[str, Any],
) -> torch.Tensor:
    if "reliability" not in augmented or "encoded_modalities" not in complete:
        return augmented["classification_logits"].new_zeros(())
    artificial = (
        batch["complete_available"]
        & (~batch["available"])
        & batch["valid"].unsqueeze(-1)
    )
    loss = augmented["classification_logits"].new_zeros(())
    if artificial.any():
        prediction = augmented["imputed_modalities"][artificial].detach()
        target = complete["encoded_modalities"].detach()[artificial]
        error = (prediction - target).square().mean(dim=-1)
        quality = torch.exp(-error).clamp(0.05, 0.95)
        loss = F.binary_cross_entropy(
            augmented["reliability"][artificial].clamp(1e-5, 1.0 - 1e-5),
            quality,
        )
    observed = batch["available"] & batch["valid"].unsqueeze(-1)
    if observed.any():
        loss = loss + 0.25 * F.binary_cross_entropy(
            augmented["reliability"][observed].clamp(1e-5, 1.0 - 1e-5),
            torch.ones_like(augmented["reliability"][observed]),
        )
    return loss


def unimodal_auxiliary_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    class_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "unimodal_logits" not in outputs:
        zero = outputs["classification_logits"].new_zeros(())
        return zero, zero
    logits = outputs["unimodal_logits"]
    labels = batch["classification_label"][:, None].expand(-1, logits.shape[1])
    supervision = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        weight=class_weights,
    )
    if "modality_weights" not in outputs:
        return supervision, logits.new_zeros(())
    valid = batch["valid"].unsqueeze(-1).to(outputs["modality_weights"].dtype)
    modality_weight = (outputs["modality_weights"] * valid).sum(dim=1)
    modality_weight = modality_weight / valid.sum(dim=1).clamp_min(1.0)
    modality_weight = modality_weight / modality_weight.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-6)
    unimodal_probability = torch.softmax(logits.detach(), dim=-1)
    teacher_probability = torch.sum(
        unimodal_probability * modality_weight.detach().unsqueeze(-1), dim=1
    )
    distillation = F.kl_div(
        torch.log_softmax(outputs["classification_logits"], dim=-1),
        teacher_probability,
        reduction="batchmean",
    )
    return supervision, distillation


def new_expert_routing_accumulator(num_experts: int) -> dict[str, Any]:
    """Create CPU-side counters for one epoch of sparse MoE routing."""
    return {
        "num_experts": int(num_experts),
        "valid_tokens": 0,
        "examples": 0,
        "top1_counts": np.zeros(num_experts, dtype=np.int64),
        "selected_counts": np.zeros(num_experts, dtype=np.int64),
        "weight_sums": np.zeros(num_experts, dtype=np.float64),
        "entropy_sum": 0.0,
        "balance_loss_sum": 0.0,
        "route_loss_sum": 0.0,
    }


def update_expert_routing(
    accumulator: dict[str, Any],
    outputs: dict[str, torch.Tensor],
    valid: torch.Tensor,
    batch_size: int,
) -> None:
    """Accumulate token-level Top-1/Top-k decisions without keeping GPU tensors."""
    router = outputs.get("router_weights")
    if router is None:
        return
    weights = router.detach()[valid]
    if weights.numel() == 0:
        return
    num_experts = int(accumulator["num_experts"])
    top1 = weights.argmax(dim=-1)
    accumulator["top1_counts"] += torch.bincount(
        top1, minlength=num_experts
    ).cpu().numpy()
    accumulator["selected_counts"] += (weights > 0.0).sum(dim=0).cpu().numpy()
    accumulator["weight_sums"] += weights.sum(dim=0).double().cpu().numpy()
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
    accumulator["entropy_sum"] += float(entropy.sum().cpu())
    accumulator["valid_tokens"] += int(weights.shape[0])
    accumulator["examples"] += int(batch_size)
    accumulator["balance_loss_sum"] += float(
        outputs.get("moe_balance_loss", weights.new_zeros(())).detach().cpu()
    ) * batch_size
    accumulator["route_loss_sum"] += float(
        outputs.get("moe_route_loss", weights.new_zeros(())).detach().cpu()
    ) * batch_size


def finalize_expert_routing(
    accumulator: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if accumulator is None or int(accumulator["valid_tokens"]) == 0:
        return None
    tokens = int(accumulator["valid_tokens"])
    examples = max(int(accumulator["examples"]), 1)
    num_experts = int(accumulator["num_experts"])
    entropy = float(accumulator["entropy_sum"]) / tokens
    maximum_entropy = math.log(max(num_experts, 2))
    top1_counts = np.asarray(accumulator["top1_counts"], dtype=np.int64)
    selected_counts = np.asarray(accumulator["selected_counts"], dtype=np.int64)
    return {
        "valid_tokens": tokens,
        "active_experts": int(np.count_nonzero(selected_counts)),
        "num_experts": num_experts,
        "top1_counts": top1_counts.tolist(),
        "top1_percent": (100.0 * top1_counts / tokens).tolist(),
        "topk_selection_percent": (100.0 * selected_counts / tokens).tolist(),
        "mean_router_weight": (
            np.asarray(accumulator["weight_sums"], dtype=np.float64) / tokens
        ).tolist(),
        "mean_entropy": entropy,
        "normalized_entropy": entropy / maximum_entropy,
        "moe_balance_loss": float(accumulator["balance_loss_sum"]) / examples,
        "moe_route_loss": float(accumulator["route_loss_sum"]) / examples,
    }


def format_expert_routing(stats: dict[str, Any] | None) -> list[str]:
    if stats is None:
        return ["  MoE routing: no valid routing observations"]

    def expert_values(key: str, suffix: str = "%") -> str:
        return " | ".join(
            f"E{index}={float(value):.2f}{suffix}"
            for index, value in enumerate(stats[key])
        )

    return [
        (
            f"  MoE routing | valid_tokens={stats['valid_tokens']} | "
            f"active={stats['active_experts']}/{stats['num_experts']} | "
            f"entropy={stats['mean_entropy']:.4f} "
            f"(normalized={stats['normalized_entropy']:.4f}) | "
            f"balance_loss={stats['moe_balance_loss']:.4f} | "
            f"route_loss={stats['moe_route_loss']:.4f}"
        ),
        "    Top-1 choice: " + expert_values("top1_percent"),
        "    Top-k selected: " + expert_values("topk_selection_percent"),
        "    Mean weight: " + expert_values("mean_router_weight", ""),
    ]


def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_weights: torch.Tensor,
    config: dict[str, Any],
    epoch: int = 1,
) -> tuple[float, dict[str, Any] | None]:
    model.train()
    total_loss = 0.0
    total_examples = 0
    training_config = config["training"]
    routing_accumulator = (
        new_expert_routing_accumulator(int(config["model"].get("num_experts", 1)))
        if getattr(model, "use_moe", False)
        else None
    )
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        warmup_epochs = int(training_config.get("complete_warmup_epochs", 0))
        complete_warmup = epoch <= warmup_epochs
        augmented = model(**model_inputs(batch, complete=complete_warmup))
        loss = task_loss(augmented, batch, class_weights, training_config)

        complete_weight = float(training_config.get("complete_view_weight", 0.0))
        consistency_weight = float(training_config.get("consistency_weight", 0.0))
        reconstruction_weight = float(
            training_config.get("imputation_reconstruction_weight", 0.0)
        )
        correlation_weight = float(
            training_config.get("correlation_distillation_weight", 0.0)
        )
        reliability_weight = float(training_config.get("reliability_weight", 0.0))
        if (
            not complete_warmup
            and (
            complete_weight > 0.0
            or consistency_weight > 0.0
            or reconstruction_weight > 0.0
            or correlation_weight > 0.0
            or reliability_weight > 0.0
            )
        ):
            complete = model(**model_inputs(batch, complete=True))
            if complete_weight > 0.0:
                loss = loss + complete_weight * task_loss(
                    complete, batch, class_weights, training_config
                )
            if consistency_weight > 0.0:
                loss = loss + consistency_weight * consistency_loss(
                    augmented, complete
                )
            if reconstruction_weight > 0.0:
                loss = loss + reconstruction_weight * imputation_reconstruction_loss(
                    augmented, complete, batch
                )
            if correlation_weight > 0.0:
                loss = loss + correlation_weight * correlation_distillation_loss(
                    augmented, complete
                )
            if reliability_weight > 0.0:
                loss = loss + reliability_weight * reliability_supervision_loss(
                    augmented, complete, batch
                )

        cross_task_weight = float(
            training_config.get("cross_task_consistency_weight", 0.0)
        )
        if cross_task_weight > 0.0:
            loss = loss + cross_task_weight * cross_task_consistency_loss(augmented)

        unimodal_supervision, unimodal_distillation = unimodal_auxiliary_loss(
            augmented, batch, class_weights
        )
        loss = loss + float(
            training_config.get("unimodal_supervision_weight", 0.0)
        ) * unimodal_supervision
        loss = loss + float(
            training_config.get("unimodal_distillation_weight", 0.0)
        ) * unimodal_distillation

        if getattr(model, "use_moe", False):
            if bool(training_config.get("enable_moe_balance_loss", True)):
                loss = loss + float(
                    training_config.get("moe_balance_weight", 0.0)
                ) * augmented["moe_balance_loss"]
            loss = loss + float(training_config.get("moe_route_weight", 0.0)) * augmented[
                "moe_route_loss"
            ]
            if "moe_diversity_loss" in augmented:
                loss = loss + float(
                    training_config.get("moe_diversity_weight", 0.0)
                ) * augmented["moe_diversity_loss"]

        batch_size = int(batch["classification_label"].shape[0])
        if routing_accumulator is not None:
            update_expert_routing(
                routing_accumulator,
                augmented,
                batch["valid"],
                batch_size,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training_config.get("gradient_clip", 1.0))
        )
        optimizer.step()
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size
    return (
        total_loss / max(total_examples, 1),
        finalize_expert_routing(routing_accumulator),
    )


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    scenario: tuple[tuple[int, ...], float] | None = None,
    decision_rule: dict[str, float] | None = None,
    calibrate: bool = False,
) -> dict[str, Any]:
    model.eval()
    class_truth: list[np.ndarray] = []
    class_logits: list[np.ndarray] = []
    regression_truth: list[np.ndarray] = []
    regression_prediction: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch(batch, device)
        if scenario is not None:
            batch = make_deterministic_missing_view(batch, *scenario)
        outputs = model(**model_inputs(batch, complete=False))
        class_truth.append(batch["classification_label"].cpu().numpy())
        class_logits.append(outputs["classification_logits"].cpu().numpy())
        regression_truth.append(batch["regression_label"].cpu().numpy())
        regression_prediction.append(
            outputs["regression_prediction"].cpu().numpy()
        )
    truth = np.concatenate(class_truth)
    logits = np.concatenate(class_logits)
    regression_true = np.concatenate(regression_truth)
    regression_predicted = np.concatenate(regression_prediction)
    if calibrate:
        decision_rule = search_decision_rule(truth, logits, regression_predicted)
    class_prediction = calibrated_class_prediction(
        logits, regression_predicted, decision_rule
    )
    metrics = all_metrics(
        truth,
        class_prediction,
        regression_true,
        regression_predicted,
    )
    if decision_rule is not None:
        metrics["decision_rule"] = decision_rule
    return metrics


def score(metrics: dict[str, Any]) -> float:
    return (
        float(metrics["macro_f1"])
        + 0.1 * float(metrics["pearson"])
        - 0.1 * float(metrics["mae"])
    )


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke:
        config = smoke_config(config)
    if args.use_lstm is not None:
        config["model"]["use_lstm"] = args.use_lstm
    if args.use_moe is not None:
        config["model"]["use_moe"] = args.use_moe
    if args.use_moe_balance_loss is not None:
        config["training"]["enable_moe_balance_loss"] = (
            args.use_moe_balance_loss
        )
    if args.moe_balance_weight is not None:
        if args.moe_balance_weight < 0.0:
            raise ValueError("--moe-balance-weight must be non-negative")
        config["training"]["moe_balance_weight"] = args.moe_balance_weight
    if args.moe_route_weight is not None:
        if args.moe_route_weight < 0.0:
            raise ValueError("--moe-route-weight must be non-negative")
        config["training"]["moe_route_weight"] = args.moe_route_weight
    if args.output_dir:
        config["output_dir"] = args.output_dir

    seed = int(config["seed"])
    set_seed(seed)
    device = select_device(args.device)
    output_dir = resolve_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(
        f"Architecture={config['model'].get('architecture', 'legacy')} | "
        f"LSTM={config['model'].get('use_lstm', False)} | Transformer=True | "
        f"MoE={config['model'].get('use_moe', True)}"
    )
    balance_enabled = bool(
        config["training"].get("enable_moe_balance_loss", True)
    )
    balance_weight = float(config["training"].get("moe_balance_weight", 0.0))
    route_weight = float(config["training"].get("moe_route_weight", 0.0))
    print(
        "MoE balance loss: "
        f"enabled={balance_enabled and config['model'].get('use_moe', True)} | "
        f"weight={balance_weight:g} | "
        "disabled behavior=monitor-only"
    )
    print(f"MoE route loss: weight={route_weight:g}")

    data = load_aligned_pickle(config["data"]["aligned_pkl"])
    if config["data"].get("normalize_audio_vision", True):
        normalizer = FeatureNormalizer.fit(data["train"])
    else:
        normalizer = FeatureNormalizer.identity()
    limits = config.get("_limits", {})
    datasets = {
        split: MoseiDataset(
            data[split],
            normalizer,
            training=split == "train",
            augmentation=config["missing_augmentation"],
            limit=limits.get(split),
        )
        for split in ("train", "valid", "test")
    }
    loaders = {
        split: make_loader(
            dataset,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=split == "train",
            num_workers=int(config["data"].get("num_workers", 0)),
        )
        for split, dataset in datasets.items()
    }
    print(
        "Samples: "
        + " | ".join(f"{split}={len(dataset)}" for split, dataset in datasets.items())
    )

    model = build_model(config["model"]).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {parameter_count:,}")
    labels = np.asarray(data["train"]["classification_labels"], dtype=np.int64)
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    class_weight_power = float(config["training"].get("class_weight_power", 1.0))
    raw_class_weights = len(labels) / (3.0 * np.maximum(counts, 1.0))
    class_weights = torch.as_tensor(
        raw_class_weights**class_weight_power, dtype=torch.float32, device=device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(config["training"].get("lr_scheduler_factor", 0.5)),
        patience=int(config["training"].get("lr_scheduler_patience", 2)),
        min_lr=float(config["training"].get("minimum_learning_rate", 1e-6)),
    )

    best_score = -math.inf
    best_accuracy = -math.inf
    best_accuracy_epoch = 0
    best_accuracy_validation: dict[str, Any] | None = None
    best_epoch = 0
    patience = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "best_model.pt"
    started = time.time()
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        epoch_started = time.time()
        if hasattr(datasets["train"], "set_epoch"):
            datasets["train"].set_epoch(epoch, int(config["training"]["epochs"]))
        loss, expert_routing = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            class_weights,
            config,
            epoch,
        )
        validation = evaluate(model, loaders["valid"], device, calibrate=True)
        current_score = score(validation)
        scheduler.step(current_score)
        current_lr = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "train_loss": loss,
            "validation": validation,
            "selection_score": current_score,
            "learning_rate": current_lr,
            "seconds": time.time() - epoch_started,
        }
        if expert_routing is not None:
            record["expert_routing"] = expert_routing
        history.append(record)
        print(
            f"Epoch {epoch:03d} | loss={loss:.6f} | lr={current_lr:.2e} | "
            + format_metrics("valid", validation)
        )
        if getattr(model, "use_moe", False):
            for line in format_expert_routing(expert_routing):
                print(line)
        else:
            print("  MoE routing: disabled")
        checkpoint_payload = {
            "model_state": model.state_dict(),
            "model_config": config["model"],
            "full_config": config,
            "normalizer": normalizer.state_dict(),
            "epoch": epoch,
            "validation": validation,
            "decision_rule": validation.get("decision_rule"),
            "class_names": ["Negative", "Neutral", "Positive"],
        }
        if float(validation["accuracy"]) > best_accuracy:
            best_accuracy = float(validation["accuracy"])
            best_accuracy_epoch = epoch
            best_accuracy_validation = validation
            checkpoint_payload["selection_metric"] = "accuracy"
            checkpoint_payload["best_accuracy"] = best_accuracy
            torch.save(checkpoint_payload, output_dir / "best_accuracy.pt")
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            patience = 0
            checkpoint_payload["best_epoch"] = best_epoch
            checkpoint_payload["best_validation"] = validation
            torch.save(checkpoint_payload, checkpoint_path)
        else:
            patience += 1
            if patience >= int(config["training"]["early_stopping_patience"]):
                print(f"Early stopping at epoch {epoch}.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    decision_rule = checkpoint.get("decision_rule")
    scenarios = {
        "complete": None,
        "text_missing_30pct": ((0,), 0.30),
        "audio_missing_30pct": ((1,), 0.30),
        "vision_missing_30pct": ((2,), 0.30),
        "audio_vision_missing_30pct": ((1, 2), 0.30),
    }
    report: dict[str, Any] = {}
    print("\nFinal test metrics")
    for name, scenario in scenarios.items():
        metrics = evaluate(
            model,
            loaders["test"],
            device,
            scenario,
            decision_rule=decision_rule,
        )
        report[name] = metrics
        print(format_metrics(name, metrics))
        print(f"  confusion_matrix={metrics['confusion_matrix']}")

    save_json(output_dir / "training_history.json", history)
    save_json(output_dir / "test_metrics.json", report)
    save_json(
        output_dir / "run_summary.json",
        {
            "best_epoch": best_epoch,
            "best_validation": checkpoint["best_validation"],
            "best_accuracy": best_accuracy,
            "best_accuracy_epoch": best_accuracy_epoch,
            "best_accuracy_validation": best_accuracy_validation,
            "parameter_count": parameter_count,
            "elapsed_seconds": time.time() - started,
            "device": str(device),
            "test": report,
        },
    )
    print(f"\nBest checkpoint: {checkpoint_path}")
    print(
        f"Best validation Accuracy: {best_accuracy:.6f} at epoch "
        f"{best_accuracy_epoch:03d}"
    )
    print(f"Best Accuracy checkpoint: {output_dir / 'best_accuracy.pt'}")
    print(f"Metrics report: {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
