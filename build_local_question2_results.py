from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import torch

from q2.config import load_config
from q2.data import (
    FeatureNormalizer,
    MODALITIES,
    MoseiDataset,
    load_aligned_pickle,
    make_loader,
    move_batch,
)
from q2.metrics import CLASS_NAMES, all_metrics, calibrated_class_prediction
from q2.model import build_model


DISPLAY_NAMES = {
    "text": "文本",
    "audio": "语音",
    "vision": "视觉",
    "text_audio": "文本 + 语音",
    "text_vision": "文本 + 视觉",
    "audio_vision": "语音 + 视觉",
    "text_audio_vision": "文本 + 语音 + 视觉",
    "single_mean": "单模态平均",
    "only_text": "仅保留文本",
    "only_audio": "仅保留语音",
    "only_vision": "仅保留视觉",
}

CLASS_NAMES_ZH = ("负向", "中性", "正向")


@dataclass(frozen=True)
class MissingScenario:
    modalities: tuple[int, ...]
    ratio: float
    position: str

    @property
    def key(self) -> tuple[tuple[int, ...], float, str]:
        return self.modalities, round(float(self.ratio), 8), self.position


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local V4 inference, robustness validation, visualizations and "
            "Question 2 report generation."
        )
    )
    parser.add_argument("--config", default="config.v4.json")
    parser.add_argument("--checkpoint", default="runs/reliability_prototype_moe_v4/best_model.pt")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", default="question2_local_results")
    parser.add_argument("--bert-model")
    parser.add_argument("--aligned-pkl")
    parser.add_argument("--attachment3-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fixed-ratio", type=float, default=0.30)
    parser.add_argument("--ratios", default="0.10,0.20,0.30,0.40,0.50")
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--skip-attachment3", action="store_true")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_ratios(value: str) -> list[float]:
    ratios = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not ratios or any(item <= 0.0 or item > 1.0 for item in ratios):
        raise ValueError("--ratios must contain comma-separated values in (0, 1]")
    return ratios


def ensure_ratio(value: float, name: str) -> float:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return float(value)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def model_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        "text": batch["text"],
        "audio": batch["audio"],
        "vision": batch["vision"],
        "available": batch["available"],
        "valid": batch["valid"],
    }


def apply_missing_scenario(
    batch: dict[str, Any], scenario: MissingScenario | None
) -> tuple[dict[str, Any], list[int]]:
    result = dict(batch)
    result["text"] = batch["complete_text"].clone()
    result["audio"] = batch["complete_audio"].clone()
    result["vision"] = batch["complete_vision"].clone()
    result["available"] = batch["complete_available"].clone()
    removed_steps: list[int] = [0] * int(result["valid"].shape[0])
    if scenario is None:
        return result, removed_steps

    for row in range(int(result["valid"].shape[0])):
        positions = torch.nonzero(result["valid"][row], as_tuple=False).flatten()
        if positions.numel() > 2:
            positions = positions[1:-1]
        if positions.numel() == 0:
            continue
        length = max(1, int(round(float(positions.numel()) * scenario.ratio)))
        length = min(length, int(positions.numel()))
        if scenario.position == "start":
            offset = 0
        elif scenario.position == "middle":
            offset = max(0, (int(positions.numel()) - length) // 2)
        elif scenario.position == "end":
            offset = int(positions.numel()) - length
        else:
            raise ValueError(f"Unknown missing position: {scenario.position}")
        chosen = positions[offset : offset + length]
        removed_steps[row] = int(chosen.numel())
        for modality in scenario.modalities:
            name = MODALITIES[modality]
            result[name][row, chosen] = 0.0
            result["available"][row, chosen, modality] = False
    return result, removed_steps


@torch.inference_mode()
def infer_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    decision_rule: dict[str, float] | None,
    scenario: MissingScenario | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    ids: list[str] = []
    truth_values: list[np.ndarray] = []
    logits_values: list[np.ndarray] = []
    regression_truth_values: list[np.ndarray] = []
    regression_prediction_values: list[np.ndarray] = []
    removed_steps: list[int] = []

    for source_batch in loader:
        batch = move_batch(source_batch, device)
        batch, batch_removed = apply_missing_scenario(batch, scenario)
        outputs = model(**model_inputs(batch))
        ids.extend([str(item) for item in source_batch["id"]])
        truth_values.append(batch["classification_label"].cpu().numpy())
        logits_values.append(outputs["classification_logits"].cpu().numpy())
        regression_truth_values.append(batch["regression_label"].cpu().numpy())
        regression_prediction_values.append(
            outputs["regression_prediction"].cpu().numpy()
        )
        removed_steps.extend(batch_removed)

    truth = np.concatenate(truth_values)
    logits = np.concatenate(logits_values)
    regression_truth = np.concatenate(regression_truth_values)
    regression_prediction = np.concatenate(regression_prediction_values)
    prediction = calibrated_class_prediction(logits, regression_prediction, decision_rule)
    probabilities = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    metrics = all_metrics(truth, prediction, regression_truth, regression_prediction)
    metrics["sample_count"] = int(len(truth))
    metrics["mean_removed_steps"] = float(np.mean(removed_steps)) if removed_steps else 0.0

    details: list[dict[str, Any]] = []
    for index, sample_id in enumerate(ids):
        predicted = int(prediction[index])
        actual = int(truth[index])
        details.append(
            {
                "sample_id": sample_id,
                "true_class_index": actual,
                "true_label": CLASS_NAMES[actual],
                "predicted_class_index": predicted,
                "predicted_label": CLASS_NAMES[predicted],
                "classification_correct": int(actual == predicted),
                "confidence": float(probabilities[index, predicted]),
                "prob_negative": float(probabilities[index, 0]),
                "prob_neutral": float(probabilities[index, 1]),
                "prob_positive": float(probabilities[index, 2]),
                "true_intensity": float(regression_truth[index]),
                "predicted_intensity": float(regression_prediction[index]),
                "absolute_intensity_error": float(
                    abs(regression_truth[index] - regression_prediction[index])
                ),
                "removed_steps": int(removed_steps[index]),
            }
        )
    return metrics, details


def scenario_name(modalities: tuple[int, ...]) -> str:
    return "_".join(MODALITIES[index] for index in modalities)


def metric_row(
    experiment: str,
    name: str,
    scenario: MissingScenario,
    metrics: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "scenario": name,
        "modalities": scenario_name(scenario.modalities),
        "missing_ratio": float(scenario.ratio),
        "missing_position": scenario.position,
        "mean_missing_steps": float(metrics["mean_removed_steps"]),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "mae": float(metrics["mae"]),
        "pearson": float(metrics["pearson"]),
        "accuracy_drop_pp": 100.0
        * (float(baseline["accuracy"]) - float(metrics["accuracy"])),
        "accuracy_retention_pct": 100.0
        * float(metrics["accuracy"])
        / max(float(baseline["accuracy"]), 1e-12),
    }


def averaged_row(
    rows: list[dict[str, Any]],
    experiment: str,
    name: str,
    ratio: float,
    position: str,
) -> dict[str, Any]:
    numeric = [
        "mean_missing_steps",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "mae",
        "pearson",
        "accuracy_drop_pp",
        "accuracy_retention_pct",
    ]
    result: dict[str, Any] = {
        "experiment": experiment,
        "scenario": name,
        "modalities": "single_mean",
        "missing_ratio": ratio,
        "missing_position": position,
    }
    for key in numeric:
        result[key] = float(np.mean([float(row[key]) for row in rows]))
    return result


def per_class_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(CLASS_NAMES):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "class_index": index,
                "class_name": name,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def build_error_attribution(
    detail_rows: list[dict[str, Any]], per_class: list[dict[str, Any]]
) -> dict[str, Any]:
    incorrect = [row for row in detail_rows if not row["classification_correct"]]
    confusion_counts: dict[str, int] = {}
    for row in incorrect:
        key = f"{row['true_label']} -> {row['predicted_label']}"
        confusion_counts[key] = confusion_counts.get(key, 0) + 1
    hardest = sorted(
        detail_rows,
        key=lambda row: (not bool(row["classification_correct"]), row["absolute_intensity_error"]),
        reverse=True,
    )[:20]
    weakest = min(per_class, key=lambda row: float(row["f1"]))
    return {
        "total_samples": len(detail_rows),
        "classification_errors": len(incorrect),
        "classification_error_rate": len(incorrect) / max(len(detail_rows), 1),
        "mean_confidence_correct": float(
            np.mean([row["confidence"] for row in detail_rows if row["classification_correct"]])
        ),
        "mean_confidence_incorrect": float(
            np.mean([row["confidence"] for row in incorrect]) if incorrect else 0.0
        ),
        "mean_intensity_error_correct": float(
            np.mean(
                [
                    row["absolute_intensity_error"]
                    for row in detail_rows
                    if row["classification_correct"]
                ]
            )
        ),
        "mean_intensity_error_incorrect": float(
            np.mean([row["absolute_intensity_error"] for row in incorrect])
            if incorrect
            else 0.0
        ),
        "weakest_class_by_f1": weakest,
        "confusion_error_counts": dict(
            sorted(confusion_counts.items(), key=lambda item: item[1], reverse=True)
        ),
        "hardest_samples": hardest,
    }


def configure_plot_style() -> None:
    font_files = (
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    )
    for font_file in font_files:
        if font_file.exists():
            fm.fontManager.addfont(str(font_file))
    plt.rcParams.update(
        {
            # 英文、数字优先Times New Roman；中文字形回退到宋体。
            "font.family": ["Times New Roman", "SimSun"],
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "figure.titlesize": 16,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "axes.titlepad": 14.0,
            "axes.labelpad": 9.0,
            "axes.grid": False,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.55,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "xtick.major.pad": 6.0,
            "ytick.major.pad": 6.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.frameon": False,
        }
    )


def style_cartesian_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply the restrained, aligned paper style shared by all result charts."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(direction="out", length=4.5, colors="#0F172A")


def save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_missing_rate(rate_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8))
    colors = {
        "text": "#2563EB",
        "audio": "#F59E0B",
        "vision": "#10B981",
        "text_audio_vision": "#7C3AED",
        "single_mean": "#111827",
    }
    labels = {
        "text": "文本模态",
        "audio": "语音模态",
        "vision": "视觉模态",
        "text_audio_vision": "三模态",
        "single_mean": "单模态平均",
    }
    for modality in labels:
        selected = [row for row in rate_rows if row["modalities"] == modality]
        selected.sort(key=lambda row: float(row["missing_ratio"]))
        if not selected:
            continue
        x = [100.0 * float(row["missing_ratio"]) for row in selected]
        axes[0].plot(
            x,
            [100.0 * float(row["accuracy"]) for row in selected],
            marker="o",
            linewidth=2.2,
            color=colors[modality],
            label=labels[modality],
        )
        axes[1].plot(
            x,
            [float(row["mae"]) for row in selected],
            marker="s",
            linewidth=2.2,
            color=colors[modality],
            label=labels[modality],
        )
    axes[0].set_title("连续缺失时长对准确率的影响")
    axes[0].set_xlabel("局部连续缺失比例（%）")
    axes[0].set_ylabel("准确率（%）")
    axes[1].set_title("连续缺失时长对平均绝对误差的影响")
    axes[1].set_xlabel("局部连续缺失比例（%）")
    axes[1].set_ylabel("平均绝对误差（越低越好）")
    for ax in axes:
        style_cartesian_axis(ax, "both")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=5,
        columnspacing=1.35,
        handlelength=2.2,
    )
    fig.suptitle("连续局部模态缺失条件下的模型鲁棒性", fontsize=16, weight="bold")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.72, wspace=0.24)
    save_figure(fig, figures_dir, "01_missing_rate_line")


def plot_type_heatmap(type_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    rows = [row for row in type_rows if row["modalities"] != "single_mean"]
    labels = [DISPLAY_NAMES.get(str(row["modalities"]), str(row["modalities"])) for row in rows]
    columns = ["准确率", "宏平均F1", "加权F1", "皮尔逊系数", "平均绝对误差"]
    raw_values = np.asarray(
        [
            [
                float(row["accuracy"]),
                float(row["macro_f1"]),
                float(row["weighted_f1"]),
                float(row["pearson"]),
                float(row["mae"]),
            ]
            for row in rows
        ]
    )
    values = np.zeros_like(raw_values)
    for column in range(raw_values.shape[1]):
        column_values = raw_values[:, column]
        span = float(column_values.max() - column_values.min())
        if span < 1e-12:
            values[:, column] = 0.5
        else:
            values[:, column] = (column_values - column_values.min()) / span
        if columns[column] == "平均绝对误差":
            values[:, column] = 1.0 - values[:, column]
    fig, ax = plt.subplots(figsize=(15.0, max(7.0, 0.85 * len(rows) + 2.5)))
    image = ax.imshow(values, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(columns)), labels=columns, rotation=0, ha="center")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            text = f"{raw_values[row_index, column_index]:.3f}"
            color = "white" if value > 0.68 else "#111827"
            ax.text(column_index, row_index, text, ha="center", va="center", color=color, fontsize=16)
    ax.set_title("不同缺失模态类型下的模型性能", fontsize=16, weight="bold")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(
        image,
        ax=ax,
        fraction=0.03,
        pad=0.03,
        label="各指标内部相对得分",
    )
    fig.tight_layout()
    save_figure(fig, figures_dir, "02_missing_type_heatmap")


def plot_missing_position(position_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    rows = [row for row in position_rows if row["modalities"] == "single_mean"]
    order = ["start", "middle", "end"]
    rows.sort(key=lambda row: order.index(str(row["missing_position"])))
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 7.0))
    accuracy = [100.0 * float(row["accuracy"]) for row in rows]
    macro_f1 = [100.0 * float(row["macro_f1"]) for row in rows]
    bars1 = ax.bar(x - width / 2, accuracy, width, label="准确率", color="#2563EB")
    bars2 = ax.bar(x + width / 2, macro_f1, width, label="宏平均F1", color="#F59E0B")
    position_names = {"start": "开头", "middle": "中间", "end": "结尾"}
    ax.set_xticks(
        x,
        [position_names.get(str(row["missing_position"]), str(row["missing_position"])) for row in rows],
    )
    ax.set_ylabel("评价指标（%）")
    ax.set_title("连续缺失片段位置对模型性能的影响", fontsize=16, weight="bold")
    ax.legend(loc="upper right", ncol=2, columnspacing=1.4, handlelength=1.8)
    ax.bar_label(bars1, fmt="%.1f", padding=3, fontsize=16)
    ax.bar_label(bars2, fmt="%.1f", padding=3, fontsize=16)
    # 准确率和宏平均F1均落在约58%--64%，固定范围便于比较位置差异。
    ax.set_ylim(57.0, 64.0)
    ax.set_yticks(np.arange(57.0, 64.1, 1.0))
    style_cartesian_axis(ax, "y")
    fig.tight_layout()
    save_figure(fig, figures_dir, "03_missing_position_bar")


def plot_confusion(metrics: dict[str, Any], figures_dir: Path) -> None:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(3), labels=CLASS_NAMES_ZH)
    ax.set_yticks(np.arange(3), labels=CLASS_NAMES_ZH)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("验证集情感极性混淆矩阵", fontsize=16, weight="bold")
    for row in range(3):
        for column in range(3):
            value = normalized[row, column]
            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n{100.0 * value:.1f}%",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "#111827",
            )
    ax.grid(False)
    ax.tick_params(axis="both", length=0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="按真实类别归一化比例")
    fig.tight_layout()
    save_figure(fig, figures_dir, "04_validation_confusion_matrix")


def plot_intensity_scatter(detail_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    truth = np.asarray([float(row["true_intensity"]) for row in detail_rows])
    prediction = np.asarray([float(row["predicted_intensity"]) for row in detail_rows])
    classes = np.asarray([int(row["true_class_index"]) for row in detail_rows])
    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    colors = ["#DC2626", "#6B7280", "#16A34A"]
    for class_index, class_name in enumerate(CLASS_NAMES_ZH):
        selected = classes == class_index
        ax.scatter(
            truth[selected],
            prediction[selected],
            s=22,
            alpha=0.6,
            color=colors[class_index],
            label=class_name,
            edgecolors="none",
        )
    low = min(float(truth.min()), float(prediction.min()))
    high = max(float(truth.max()), float(prediction.max()))
    ax.plot([low, high], [low, high], linestyle="--", color="#111827", linewidth=1.5)
    ax.set_xlabel("真实情感强度")
    ax.set_ylabel("预测情感强度")
    ax.set_title("验证集情感强度预测结果", fontsize=16, weight="bold")
    ax.legend(loc="upper left", ncol=3, columnspacing=1.2, handletextpad=0.45)
    ax.set_aspect("equal", adjustable="box")
    style_cartesian_axis(ax, "both")
    fig.tight_layout()
    save_figure(fig, figures_dir, "05_validation_intensity_scatter")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_attachment3_distribution(
    prediction_rows: list[dict[str, str]], figures_dir: Path
) -> None:
    counts = [
        sum(row["predicted_label"] == name for row in prediction_rows)
        for name in CLASS_NAMES
    ]
    intensity = [float(row["predicted_intensity"]) for row in prediction_rows]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.5))
    bars = axes[0].bar(CLASS_NAMES_ZH, counts, color=["#DC2626", "#6B7280", "#16A34A"])
    axes[0].bar_label(bars, padding=3)
    axes[0].set_title("附件3情感极性预测分布")
    axes[0].set_ylabel("样本数量")
    axes[1].hist(intensity, bins=18, color="#2563EB", alpha=0.82, edgecolor="white")
    axes[1].axvline(float(np.mean(intensity)), color="#DC2626", linestyle="--", label="均值")
    axes[1].set_title("附件3情感强度预测分布")
    axes[1].set_xlabel("预测情感强度")
    axes[1].set_ylabel("样本数量")
    axes[1].legend(loc="upper right")
    for ax in axes:
        style_cartesian_axis(ax, "y")
    fig.suptitle("附件3全量样本预测结果汇总", fontsize=16, weight="bold")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.83, wspace=0.23)
    save_figure(fig, figures_dir, "06_attachment3_distribution")


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values: list[str] = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report(
    output_dir: Path,
    config: dict[str, Any],
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    baseline: dict[str, Any],
    per_class: list[dict[str, Any]],
    rate_rows: list[dict[str, Any]],
    type_rows: list[dict[str, Any]],
    position_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    error_analysis: dict[str, Any],
    attachment3_rows: list[dict[str, str]],
) -> None:
    model = checkpoint["model_config"]
    training = config["training"]
    augmentation = config["missing_augmentation"]
    weakest = error_analysis["weakest_class_by_f1"]
    worst_type = max(type_rows, key=lambda row: float(row["accuracy_drop_pp"]))
    mean_rate_rows = [row for row in rate_rows if row["modalities"] == "single_mean"]
    most_severe_rate = max(mean_rate_rows, key=lambda row: float(row["missing_ratio"]))
    worst_position = min(
        [row for row in position_rows if row["modalities"] == "single_mean"],
        key=lambda row: float(row["accuracy"]),
    )

    if attachment3_rows:
        class_counts = {
            name: sum(row["predicted_label"] == name for row in attachment3_rows)
            for name in CLASS_NAMES
        }
        mean_attachment3_intensity = float(
            np.mean([float(row["predicted_intensity"]) for row in attachment3_rows])
        )
        attachment_summary = (
            f"附件3共完成 **{len(attachment3_rows)}** 个样本的全量预测。"
            f"负向/中性/正向数量分别为 {class_counts['Negative']}/"
            f"{class_counts['Neutral']}/{class_counts['Positive']}，"
            f"平均预测强度为 {mean_attachment3_intensity:.4f}。"
        )
    else:
        attachment_summary = "本次运行使用了 `--skip-attachment3`，未执行附件3推理。"

    report = f"""# 问题2：模态信息缺失条件下的情感预测建模与验证

生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
最佳权重：`{checkpoint_path}`  
模型架构：`{model.get('architecture', 'reliability_prototype_moe')}`  
最佳训练轮次：{checkpoint.get('best_epoch', checkpoint.get('epoch', 'unknown'))}

## 1. 建模原理与网络结构

本方案采用 V4 **可靠性估计—原型增强—稀疏专家融合模型**。输入为长度至多
{model.get('max_steps', 50)} 的对齐文本、语音和视觉序列，原始维度分别为
768、74 和 35。三模态先投影到 {model.get('d_model', 192)} 维公共空间，并显式输入
时刻级可用性掩码。每个模态使用 {model.get('unimodal_layers', 2)} 层缺失感知
Transformer 建模局部上下文；共享恢复网络根据其他可用模态重建局部缺失表示；
可靠性分支逐时刻估计三模态可信程度；随后由可靠性加权流和跨模态协同流组成
双流融合。稀疏 MoE 包含 {model.get('num_experts', 6)} 个专家，每个时刻选择
Top-{model.get('top_k', 2)} 专家，并保留共享专家防止路由坍缩。最终通过
{model.get('final_layers', 1)} 层 Transformer、注意力/均值池化以及原型增强分类头，
联合输出三分类情感极性和区间 [-3,3] 的情感强度。

### 1.1 目标函数

总目标由分类、强度回归、完整视图监督、一致性、缺失重建、相关性蒸馏、可靠性、
类别原型、单模态监督、单模态蒸馏、跨任务一致性和 MoE 辅助项组成：

```text
L = {training.get('classification_weight', 1.0)} L_cls
  + {training.get('regression_weight', 0.25)} L_reg
  + {training.get('complete_view_weight', 0.25)} L_complete
  + {training.get('consistency_weight', 0.3)} L_consistency
  + {training.get('imputation_reconstruction_weight', 0.2)} L_reconstruction
  + {training.get('correlation_distillation_weight', 0.08)} L_correlation
  + {training.get('reliability_weight', 0.08)} L_reliability
  + {training.get('prototype_loss_weight', 0.12)} L_prototype
  + {training.get('unimodal_supervision_weight', 0.12)} L_unimodal
  + {training.get('unimodal_distillation_weight', 0.05)} L_distillation
  + {training.get('cross_task_consistency_weight', 0.08)} L_cross_task
  + {training.get('moe_balance_weight', 0.01)} L_balance
  + {training.get('moe_route_weight', 0.01)} L_route
```

### 1.2 训练方案与关键参数

- 最大训练轮数：{training.get('epochs', 55)}；批量大小：{training.get('batch_size', 24)}。
- AdamW 初始学习率：{training.get('learning_rate', 0.00015)}；权重衰减：{training.get('weight_decay', 0.0005)}。
- 前 {training.get('complete_warmup_epochs', 5)} 轮采用完整模态预热，之后逐步加入连续局部缺失增强。
- 缺失增强概率由 {augmentation.get('start_probability', 0.35)} 递增至 {augmentation.get('probability', 0.8)}，最大缺失率为 {augmentation.get('max_ratio', 0.5)}。
- 验证集同时用于早停、最佳权重选择以及分类—回归联合决策阈值校准；附件3不参与模型选择。

## 2. 验证集基础性能

| Accuracy | Macro-F1 | Weighted-F1 | MAE | Pearson | 样本数 |
| --- | --- | --- | --- | --- | --- |
| {baseline['accuracy']:.4f} | {baseline['macro_f1']:.4f} | {baseline['weighted_f1']:.4f} | {baseline['mae']:.4f} | {baseline['pearson']:.4f} | {baseline['sample_count']} |

{markdown_table(per_class, [('class_name', '类别'), ('support', '样本数'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1')])}

![验证集混淆矩阵](figures/04_validation_confusion_matrix.png)

![情感强度预测散点图](figures/05_validation_intensity_scatter.png)

## 3. 缺失模态类型、位置与时长影响

### 3.1 缺失模态类型

{markdown_table(type_rows, [('scenario', '场景'), ('missing_ratio', '缺失率'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1'), ('mae', 'MAE'), ('pearson', 'Pearson'), ('accuracy_drop_pp', '准确率下降/pp')])}

固定缺失率下影响最大的类型为 **{DISPLAY_NAMES.get(str(worst_type['modalities']), worst_type['modalities'])}**，
准确率下降 {worst_type['accuracy_drop_pp']:.2f} 个百分点。

![缺失类型热力图](figures/02_missing_type_heatmap.png)

### 3.2 缺失率与连续缺失时长

缺失率按照每个样本有效时间步数计算，因此“缺失率”同时给出了连续缺失片段的相对时长。
最长实验片段占有效内容 {100.0 * most_severe_rate['missing_ratio']:.0f}%，单模态平均准确率为
{100.0 * most_severe_rate['accuracy']:.2f}%，相对完整输入下降
{most_severe_rate['accuracy_drop_pp']:.2f} 个百分点。

{markdown_table(mean_rate_rows, [('missing_ratio', '连续缺失比例'), ('mean_missing_steps', '平均缺失时间步'), ('accuracy', '平均Accuracy'), ('macro_f1', '平均Macro-F1'), ('mae', '平均MAE'), ('accuracy_drop_pp', '准确率下降/pp')])}

![缺失时长折线图](figures/01_missing_rate_line.png)

### 3.3 缺失位置

{markdown_table([row for row in position_rows if row['modalities'] == 'single_mean'], [('missing_position', '缺失位置'), ('accuracy', '平均Accuracy'), ('macro_f1', '平均Macro-F1'), ('mae', '平均MAE'), ('accuracy_drop_pp', '准确率下降/pp')])}

三个位置中 **{str(worst_position['missing_position']).title()}** 对准确率影响最大。

![缺失位置柱状图](figures/03_missing_position_bar.png)

## 4. 输入模态消融实验

该实验不重新训练网络，而是在验证时仅保留指定单模态，用于量化各模态独立贡献。

{markdown_table(ablation_rows, [('scenario', '保留模态'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1'), ('mae', 'MAE'), ('pearson', 'Pearson'), ('accuracy_drop_pp', '准确率下降/pp')])}

## 5. 附件3全量预测

{attachment_summary}

- 全量 CSV：[`predictions/attachment3_predictions.csv`](predictions/attachment3_predictions.csv)
- 全量 JSON：[`predictions/attachment3_predictions.json`](predictions/attachment3_predictions.json)

![附件3预测分布](figures/06_attachment3_distribution.png)

附件3为无标签专项测试集，因此不得报告其 Accuracy、F1、MAE 或 Pearson；这些指标仅在附件2验证集上计算。

## 6. 错误归因

- 验证集分类错误率为 {100.0 * error_analysis['classification_error_rate']:.2f}%。
- F1最低的类别为 **{weakest['class_name']}**，F1={weakest['f1']:.4f}，说明该类别是分类瓶颈。
- 分类正确样本平均强度绝对误差为 {error_analysis['mean_intensity_error_correct']:.4f}；分类错误样本为 {error_analysis['mean_intensity_error_incorrect']:.4f}。
- 正确样本平均预测置信度为 {error_analysis['mean_confidence_correct']:.4f}；错误样本为 {error_analysis['mean_confidence_incorrect']:.4f}。
- 详细误差样本、混淆方向和最困难样本见 `errors/validation_error_attribution.csv` 与 `errors/error_attribution_summary.json`。

## 7. 结果文件说明

- `predictions/`：附件3全量极性、强度、概率、缺失率、专家权重和可靠性结果。
- `metrics/`：验证集完整输入、缺失类型、缺失率、缺失位置及输入模态消融结果。
- `errors/`：逐样本验证结果和错误归因。
- `figures/`：折线图、热力图、柱状图、混淆矩阵、散点图及预测分布图。
- `reproducibility/`：实际运行配置、参数和文件清单。
"""
    (output_dir / "question2_results_report.md").write_text(report, encoding="utf-8")


def make_manifest(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name in {"MANIFEST.json", "MANIFEST.csv"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(
            {
                "path": path.relative_to(output_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    return rows


def run_attachment3_prediction(
    script_dir: Path,
    runtime_config_path: Path,
    checkpoint_path: Path,
    device_name: str,
    prediction_path: Path,
) -> None:
    command = [
        sys.executable,
        str(script_dir / "predict_attachment3.py"),
        "--config",
        str(runtime_config_path),
        "--checkpoint",
        str(checkpoint_path),
        "--device",
        device_name,
        "--output",
        str(prediction_path),
    ]
    print("\nRunning Attachment 3 inference:")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))
    subprocess.run(command, cwd=script_dir, check=True)


def main() -> None:
    args = parse_args()
    ratios = parse_ratios(args.ratios)
    fixed_ratio = ensure_ratio(args.fixed_ratio, "--fixed-ratio")
    script_dir = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (script_dir / config_path).resolve()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (script_dir / checkpoint_path).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (script_dir / output_dir).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Download the server best_model.pt and pass it with --checkpoint."
        )

    config = load_config(config_path)
    if args.aligned_pkl:
        config["data"]["aligned_pkl"] = str(Path(args.aligned_pkl).resolve())
    if args.attachment3_dir:
        config["data"]["attachment3_dir"] = str(Path(args.attachment3_dir).resolve())
    if args.bert_model:
        candidate = Path(args.bert_model)
        config["data"]["bert_model"] = (
            str(candidate.resolve()) if candidate.exists() else args.bert_model
        )
        config["data"]["bert_local_files_only"] = True
    if args.batch_size:
        config["training"]["batch_size"] = int(args.batch_size)
    config["data"]["num_workers"] = int(args.num_workers)

    device = select_device(args.device)
    device_name = device.type
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output directory: {output_dir}")

    for name in ("metrics", "predictions", "errors", "figures", "reproducibility"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_checkpoint = {"model_state", "model_config", "normalizer"}
    missing_checkpoint = required_checkpoint - set(checkpoint)
    if missing_checkpoint:
        raise KeyError(f"Checkpoint is missing fields: {sorted(missing_checkpoint)}")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model: {type(model).__name__} | parameters={parameter_count:,}")

    aligned_path = Path(config["data"]["aligned_pkl"])
    if not aligned_path.is_file():
        raise FileNotFoundError(f"Attachment 2 aligned PKL not found: {aligned_path}")
    aligned = load_aligned_pickle(aligned_path)
    normalizer = FeatureNormalizer.from_state_dict(checkpoint["normalizer"])
    validation_dataset = MoseiDataset(
        aligned["valid"],
        normalizer,
        training=False,
        augmentation={"enabled": False},
        limit=args.max_validation_samples,
    )
    validation_loader = make_loader(
        validation_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
    )
    print(f"Validation samples: {len(validation_dataset)}")
    decision_rule = checkpoint.get("decision_rule")

    print("\n[1/5] Complete-input validation")
    baseline, validation_details = infer_loader(
        model, validation_loader, device, decision_rule, scenario=None
    )
    print(
        "complete | "
        f"Accuracy={baseline['accuracy']:.6f} | Macro-F1={baseline['macro_f1']:.6f} | "
        f"MAE={baseline['mae']:.6f} | Pearson={baseline['pearson']:.6f}"
    )
    save_json(output_dir / "metrics" / "validation_complete.json", baseline)
    write_csv(output_dir / "errors" / "validation_error_attribution.csv", validation_details)
    per_class = per_class_rows(baseline)
    write_csv(output_dir / "metrics" / "validation_per_class.csv", per_class)
    error_analysis = build_error_attribution(validation_details, per_class)
    save_json(output_dir / "errors" / "error_attribution_summary.json", error_analysis)

    cache: dict[tuple[tuple[int, ...], float, str], dict[str, Any]] = {}

    def evaluate_cached(scenario: MissingScenario) -> dict[str, Any]:
        if scenario.key not in cache:
            metrics, _ = infer_loader(
                model, validation_loader, device, decision_rule, scenario=scenario
            )
            cache[scenario.key] = metrics
        return cache[scenario.key]

    print("\n[2/5] Missing-rate and duration experiments")
    rate_rows: list[dict[str, Any]] = []
    rate_modalities = ((0,), (1,), (2,), (0, 1, 2))
    for ratio in ratios:
        single_rows: list[dict[str, Any]] = []
        for modalities in rate_modalities:
            scenario = MissingScenario(modalities, ratio, "middle")
            metrics = evaluate_cached(scenario)
            row = metric_row(
                "missing_rate",
                f"{scenario_name(modalities)}_{int(round(100 * ratio))}pct",
                scenario,
                metrics,
                baseline,
            )
            rate_rows.append(row)
            if len(modalities) == 1:
                single_rows.append(row)
        rate_rows.append(
            averaged_row(single_rows, "missing_rate", f"single_mean_{int(round(100 * ratio))}pct", ratio, "middle")
        )
        print(
            f"ratio={ratio:.0%} | single mean Accuracy={rate_rows[-1]['accuracy']:.6f} | "
            f"drop={rate_rows[-1]['accuracy_drop_pp']:.2f} pp"
        )
    write_csv(output_dir / "metrics" / "missing_rate_duration_results.csv", rate_rows)
    save_json(output_dir / "metrics" / "missing_rate_duration_results.json", rate_rows)

    print("\n[3/5] Missing-type experiments")
    type_rows: list[dict[str, Any]] = []
    combinations = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
    for modalities in combinations:
        scenario = MissingScenario(modalities, fixed_ratio, "middle")
        metrics = evaluate_cached(scenario)
        row = metric_row(
            "missing_type",
            f"{scenario_name(modalities)}_missing",
            scenario,
            metrics,
            baseline,
        )
        type_rows.append(row)
        print(
            f"{row['scenario']}: Accuracy={row['accuracy']:.6f} | "
            f"Macro-F1={row['macro_f1']:.6f} | drop={row['accuracy_drop_pp']:.2f} pp"
        )
    write_csv(output_dir / "metrics" / "missing_type_results.csv", type_rows)
    save_json(output_dir / "metrics" / "missing_type_results.json", type_rows)

    print("\n[4/5] Missing-position and modality-ablation experiments")
    position_rows: list[dict[str, Any]] = []
    for position in ("start", "middle", "end"):
        single_rows = []
        for modalities in ((0,), (1,), (2,)):
            scenario = MissingScenario(modalities, fixed_ratio, position)
            metrics = evaluate_cached(scenario)
            row = metric_row(
                "missing_position",
                f"{scenario_name(modalities)}_{position}",
                scenario,
                metrics,
                baseline,
            )
            position_rows.append(row)
            single_rows.append(row)
        position_rows.append(
            averaged_row(single_rows, "missing_position", f"single_mean_{position}", fixed_ratio, position)
        )
    write_csv(output_dir / "metrics" / "missing_position_results.csv", position_rows)
    save_json(output_dir / "metrics" / "missing_position_results.json", position_rows)

    ablation_specs = {
        "only_text": (1, 2),
        "only_audio": (0, 2),
        "only_vision": (0, 1),
    }
    ablation_rows: list[dict[str, Any]] = []
    for name, removed in ablation_specs.items():
        scenario = MissingScenario(removed, 1.0, "middle")
        metrics = evaluate_cached(scenario)
        row = metric_row("modality_ablation", name, scenario, metrics, baseline)
        row["retained_modality"] = name.replace("only_", "")
        ablation_rows.append(row)
        print(
            f"{name}: Accuracy={row['accuracy']:.6f} | Macro-F1={row['macro_f1']:.6f}"
        )
    write_csv(output_dir / "metrics" / "modality_ablation_results.csv", ablation_rows)
    save_json(output_dir / "metrics" / "modality_ablation_results.json", ablation_rows)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[5/5] Attachment 3 prediction and report generation")
    runtime_config = json.loads(json.dumps(config))
    runtime_config.pop("_config_path", None)
    runtime_config["output_dir"] = str(output_dir)
    runtime_config_path = output_dir / "reproducibility" / "runtime_config.json"
    save_json(runtime_config_path, runtime_config)
    report_config = checkpoint.get("full_config", config)
    save_json(
        output_dir / "reproducibility" / "checkpoint_full_config.json",
        report_config,
    )
    save_json(
        output_dir / "reproducibility" / "run_arguments.json",
        {
            **vars(args),
            "resolved_config": str(config_path),
            "resolved_checkpoint": str(checkpoint_path),
            "resolved_output_dir": str(output_dir),
            "device_used": device_name,
            "parameter_count": parameter_count,
        },
    )

    prediction_path = output_dir / "predictions" / "attachment3_predictions.csv"
    attachment3_rows: list[dict[str, str]] = []
    if not args.skip_attachment3:
        run_attachment3_prediction(
            script_dir,
            runtime_config_path,
            checkpoint_path,
            device_name,
            prediction_path,
        )
        attachment3_rows = read_csv(prediction_path)

    configure_plot_style()
    figures_dir = output_dir / "figures"
    plot_missing_rate(rate_rows, figures_dir)
    plot_type_heatmap(type_rows, figures_dir)
    plot_missing_position(position_rows, figures_dir)
    plot_confusion(baseline, figures_dir)
    plot_intensity_scatter(validation_details, figures_dir)
    if attachment3_rows:
        plot_attachment3_distribution(attachment3_rows, figures_dir)

    build_report(
        output_dir,
        report_config,
        checkpoint_path,
        checkpoint,
        baseline,
        per_class,
        rate_rows,
        type_rows,
        position_rows,
        ablation_rows,
        error_analysis,
        attachment3_rows,
    )
    manifest = make_manifest(output_dir)
    save_json(output_dir / "MANIFEST.json", manifest)
    write_csv(output_dir / "MANIFEST.csv", manifest)
    print("\nCompleted Question 2 local inference and validation package.")
    print(f"Report: {output_dir / 'question2_results_report.md'}")
    print(f"Predictions: {prediction_path if attachment3_rows else 'skipped'}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
