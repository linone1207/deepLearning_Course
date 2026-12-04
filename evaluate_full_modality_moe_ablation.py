from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from q2.config import load_config
from q2.data import FeatureNormalizer, MoseiDataset, load_aligned_pickle, make_loader, move_batch
from q2.metrics import all_metrics, calibrated_class_prediction, format_metrics
from q2.model import build_model


MODALITIES = ("text", "audio", "vision")
MODEL_NAMES = ("with_moe", "without_moe")
SCENARIOS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("complete", ()),
    ("text_fully_missing", (0,)),
    ("audio_fully_missing", (1,)),
    ("vision_fully_missing", (2,)),
    ("text_vision_fully_missing", (0, 2)),
    ("text_audio_fully_missing", (0, 1)),
    ("audio_vision_fully_missing", (1, 2)),
    ("all_modalities_fully_missing", (0, 1, 2)),
)
SCENARIO_ZH = {
    "complete": "三模态完整",
    "text_fully_missing": "文本完全缺失",
    "audio_fully_missing": "语音完全缺失",
    "vision_fully_missing": "视觉完全缺失",
    "text_vision_fully_missing": "文本+视觉完全缺失",
    "text_audio_fully_missing": "文本+语音完全缺失",
    "audio_vision_fully_missing": "语音+视觉完全缺失",
    "all_modalities_fully_missing": "三模态完全缺失",
}
MODALITY_ZH = {"text": "文本", "audio": "语音", "vision": "视觉"}
METRIC_KEYS = ("accuracy", "macro_f1", "weighted_f1", "mae", "pearson")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare V4 with/without MoE under complete whole-modality removal."
    )
    parser.add_argument("--config", default="config.autodl.v4_max.json")
    parser.add_argument(
        "--moe-checkpoint",
        default="runs/reliability_prototype_moe_v4/best_model.pt",
    )
    parser.add_argument(
        "--no-moe-checkpoint",
        default="runs/reliability_prototype_no_moe_v4/best_model.pt",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--output-dir",
        default="runs/full_modality_moe_ablation",
    )
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def resolve_from_project(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(config["_config_path"]).parent / path
    return path.resolve()


def checkpoint_model_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    model_config = checkpoint.get("model_config")
    if isinstance(model_config, dict):
        return model_config
    for key in ("full_config", "config"):
        container = checkpoint.get(key)
        if isinstance(container, dict) and isinstance(container.get("model"), dict):
            return container["model"]
    raise KeyError("Checkpoint has no model_config or full_config['model'].")


def completely_remove_modalities(
    batch: dict[str, Any], modalities: tuple[int, ...]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Remove selected modalities at every time step.

    This intentionally differs from make_deterministic_missing_view(..., ratio=1):
    the local-missing helper preserves the first and last valid positions, while
    this stress test closes the selected modality paths completely.
    """

    result = dict(batch)
    result["text"] = batch["complete_text"].clone()
    result["audio"] = batch["complete_audio"].clone()
    result["vision"] = batch["complete_vision"].clone()
    result["available"] = batch["complete_available"].clone()

    valid_modalities = batch["valid"].unsqueeze(-1).expand_as(result["available"])
    observed = batch["complete_available"] & valid_modalities
    selected = torch.zeros_like(result["available"])
    if modalities:
        selected[:, :, list(modalities)] = True
    selected_observed = observed & selected

    for modality in modalities:
        result[MODALITIES[modality]].zero_()
        result["available"][:, :, modality] = False

    return result, {
        "removed_observed_slots": int(selected_observed.sum().item()),
        "selected_observed_slots": int(selected_observed.sum().item()),
        "all_observed_slots": int(observed.sum().item()),
    }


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
    modalities: tuple[int, ...],
    decision_rule: dict[str, float] | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    truths: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    regression_truths: list[np.ndarray] = []
    regression_predictions: list[np.ndarray] = []
    totals = {
        "removed_observed_slots": 0,
        "selected_observed_slots": 0,
        "all_observed_slots": 0,
    }

    for original_batch in loader:
        original_batch = move_batch(original_batch, device)
        batch, counts = completely_remove_modalities(original_batch, modalities)
        for key in totals:
            totals[key] += counts[key]

        output = model(**model_inputs(batch))
        truths.append(batch["classification_label"].cpu().numpy())
        logits.append(output["classification_logits"].cpu().numpy())
        regression_truths.append(batch["regression_label"].cpu().numpy())
        regression_predictions.append(output["regression_prediction"].cpu().numpy())

    truth = np.concatenate(truths)
    class_logits = np.concatenate(logits)
    regression_truth = np.concatenate(regression_truths)
    regression_prediction = np.concatenate(regression_predictions)
    prediction = calibrated_class_prediction(
        class_logits, regression_prediction, decision_rule
    )
    metrics = all_metrics(truth, prediction, regression_truth, regression_prediction)
    proportions = {
        "selected_modality_missing_ratio": (
            totals["removed_observed_slots"] / totals["selected_observed_slots"]
            if totals["selected_observed_slots"] else 0.0
        ),
        "global_observed_feature_missing_ratio": (
            totals["removed_observed_slots"] / totals["all_observed_slots"]
            if totals["all_observed_slots"] else 0.0
        ),
    }
    return metrics, proportions


def evaluate_checkpoint(
    label: str,
    expected_use_moe: bool,
    checkpoint_path: Path,
    raw_data: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{label} checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint_model_config(checkpoint)
    full_config = checkpoint.get("full_config", {})
    training_seed = full_config.get("seed", "unknown") if isinstance(full_config, dict) else "unknown"
    actual_use_moe = bool(model_config.get("use_moe", False))
    if actual_use_moe != expected_use_moe:
        raise ValueError(
            f"{label} checkpoint use_moe={actual_use_moe}, expected {expected_use_moe}: "
            f"{checkpoint_path}"
        )
    if "model_state" not in checkpoint or "normalizer" not in checkpoint:
        raise KeyError(f"{checkpoint_path} must contain model_state and normalizer")

    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    normalizer = FeatureNormalizer.from_state_dict(checkpoint["normalizer"])
    dataset = MoseiDataset(
        raw_data["test"],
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
    decision_rule = checkpoint.get("decision_rule")
    rows: list[dict[str, Any]] = []
    complete_accuracy: float | None = None

    print(f"\n{'=' * 78}")
    print(
        f"Model={label} | use_moe={actual_use_moe} | "
        f"training_seed={training_seed} | checkpoint={checkpoint_path} | samples={len(dataset)}"
    )
    print(f"{'=' * 78}")

    for scenario, modalities in SCENARIOS:
        metrics, proportions = evaluate_scenario(
            model, loader, device, modalities, decision_rule
        )
        if complete_accuracy is None:
            complete_accuracy = float(metrics["accuracy"])
        missing_names = "+".join(MODALITIES[index] for index in modalities) or "none"
        retained_names = "+".join(
            name for index, name in enumerate(MODALITIES) if index not in modalities
        ) or "none"
        record = {
            "model": label,
            "use_moe": actual_use_moe,
            "training_seed": training_seed,
            "checkpoint": str(checkpoint_path),
            "scenario": scenario,
            "scenario_zh": SCENARIO_ZH[scenario],
            "fully_missing_modalities": missing_names,
            "retained_modalities": retained_names,
            "missing_modality_count": len(modalities),
            **proportions,
            **metrics,
            "accuracy_percent": 100.0 * float(metrics["accuracy"]),
            "accuracy_retention_percent": (
                100.0 * float(metrics["accuracy"]) / complete_accuracy
                if complete_accuracy > 0 else 0.0
            ),
            "accuracy_drop_percentage_points": 100.0 * (
                complete_accuracy - float(metrics["accuracy"])
            ),
        }
        rows.append(record)
        print(format_metrics(scenario, metrics))
        print(
            f"  fully_missing={missing_names} | retained={retained_names} | "
            f"selected_missing={100.0 * proportions['selected_modality_missing_ratio']:.2f}% | "
            f"global_missing={100.0 * proportions['global_observed_feature_missing_ratio']:.2f}% | "
            f"drop={record['accuracy_drop_percentage_points']:.2f} pp"
        )

    del model, loader, dataset, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def configure_matplotlib() -> None:
    import matplotlib
    from matplotlib import font_manager

    names = {font.name for font in font_manager.fontManager.ttflist}
    english = next(
        (name for name in ("Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif") if name in names),
        "DejaVu Serif",
    )
    chinese = next(
        (
            name
            for name in (
                "SimSun", "宋体", "Songti SC", "STSong", "Noto Serif CJK SC",
                "Source Han Serif SC", "Noto Serif CJK JP", "AR PL UMing CN",
            )
            if name in names
        ),
        "DejaVu Serif",
    )
    matplotlib.rcParams.update(
        {
            "font.family": [english, chinese],
            "font.serif": [english, chinese, "DejaVu Serif"],
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "legend.fontsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    if chinese == "DejaVu Serif":
        print("[warning] 未检测到宋体类中文字体；AutoDL请安装 fonts-noto-cjk。")
    else:
        print(f"[font] English={english} | Chinese={chinese} | size=16pt")


def save_figure(fig: Any, base: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            base.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )


def make_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["model"], row["scenario"]): row for row in rows}
    comparison = []
    for scenario, _ in SCENARIOS:
        with_moe = by_key[("with_moe", scenario)]
        without_moe = by_key[("without_moe", scenario)]
        comparison.append(
            {
                "scenario": scenario,
                "scenario_zh": SCENARIO_ZH[scenario],
                "with_moe_accuracy": with_moe["accuracy"],
                "without_moe_accuracy": without_moe["accuracy"],
                "moe_accuracy_gain_percentage_points": 100.0
                * (with_moe["accuracy"] - without_moe["accuracy"]),
                "with_moe_macro_f1": with_moe["macro_f1"],
                "without_moe_macro_f1": without_moe["macro_f1"],
                "moe_macro_f1_gain_percentage_points": 100.0
                * (with_moe["macro_f1"] - without_moe["macro_f1"]),
                "with_moe_mae": with_moe["mae"],
                "without_moe_mae": without_moe["mae"],
                "moe_mae_reduction": without_moe["mae"] - with_moe["mae"],
                "with_moe_pearson": with_moe["pearson"],
                "without_moe_pearson": without_moe["pearson"],
            }
        )
    return comparison


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            value = dict(row)
            if isinstance(value.get("confusion_matrix"), list):
                value["confusion_matrix"] = json.dumps(
                    value["confusion_matrix"], ensure_ascii=False
                )
            writer.writerow(value)


def draw_figures(
    rows: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    labels = [SCENARIO_ZH[name] for name, _ in SCENARIOS]
    x = np.arange(len(labels))
    by_key = {(row["model"], row["scenario"]): row for row in rows}
    with_moe = np.asarray(
        [100.0 * by_key[("with_moe", name)]["accuracy"] for name, _ in SCENARIOS]
    )
    without_moe = np.asarray(
        [100.0 * by_key[("without_moe", name)]["accuracy"] for name, _ in SCENARIOS]
    )

    fig, ax = plt.subplots(figsize=(18, 8), constrained_layout=True)
    width = 0.36
    bars_a = ax.bar(x - width / 2, with_moe, width, label="有 MoE", color="#3E64C5")
    bars_b = ax.bar(x + width / 2, without_moe, width, label="无 MoE", color="#E5A02D")
    ax.bar_label(bars_a, labels=[f"{value:.1f}" for value in with_moe], padding=3)
    ax.bar_label(bars_b, labels=[f"{value:.1f}" for value in without_moe], padding=3)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("准确率（%）")
    ax.set_ylim(0, 100)
    ax.set_title("整模态完全缺失压力测试：有无 MoE 的准确率对比", loc="left")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, output_dir / "图1_有无MoE完全缺失准确率对比")
    plt.close(fig)

    accuracy_gain = np.asarray(
        [row["moe_accuracy_gain_percentage_points"] for row in comparison]
    )
    f1_gain = np.asarray(
        [row["moe_macro_f1_gain_percentage_points"] for row in comparison]
    )
    fig, ax = plt.subplots(figsize=(18, 8), constrained_layout=True)
    ax.plot(x, accuracy_gain, marker="o", linewidth=2.2, color="#3E64C5", label="准确率增益")
    ax.plot(x, f1_gain, marker="s", linewidth=2.2, color="#2B8C69", label="宏平均F1增益")
    ax.axhline(0.0, color="#555555", linewidth=1.0)
    for index, value in enumerate(accuracy_gain):
        ax.annotate(f"{value:+.2f}", (index, value), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("MoE 相对无 MoE 的增益（百分点）")
    ax.set_title("不同整模态缺失场景下的 MoE 性能增益", loc="left")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, output_dir / "图2_MoE完全缺失场景增益")
    plt.close(fig)


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
) -> None:
    by_key = {(row["model"], row["scenario"]): row for row in rows}
    moe_seed = by_key[("with_moe", "complete")]["training_seed"]
    no_moe_seed = by_key[("without_moe", "complete")]["training_seed"]
    lines = [
        "# 问题2：有无 MoE 的整模态完全缺失消融",
        "",
        "> 本实验是对局部连续缺失主实验的极端压力测试。整模态完全缺失超出题目主要设定，",
        "> 用于检验模型退化边界，不能替代30%局部缺失实验。",
        "",
        f"训练随机种子：有MoE={moe_seed}，无MoE={no_moe_seed}。",
        (
            "**注意：两个检查点的随机种子不同，因此属于现有模型对比，不是严格单变量消融。**"
            if moe_seed != no_moe_seed
            else "两个检查点随机种子一致，可作为更严格的MoE单变量消融。"
        ),
        "",
        "| 场景 | 有MoE Accuracy | 无MoE Accuracy | MoE增益/pp | 有MoE Macro-F1 | 无MoE Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in comparison:
        lines.append(
            f"| {item['scenario_zh']} | {100 * item['with_moe_accuracy']:.2f}% | "
            f"{100 * item['without_moe_accuracy']:.2f}% | "
            f"{item['moe_accuracy_gain_percentage_points']:+.2f} | "
            f"{item['with_moe_macro_f1']:.4f} | {item['without_moe_macro_f1']:.4f} |"
        )
    lines += [
        "",
        "## 解读原则",
        "",
        "- 单模态完全缺失：检验其余两个模态能否补偿被删除模态。",
        "- 双模态完全缺失：等价于只保留一个模态，反映单模态独立判别能力。",
        "- 三模态完全缺失：模型只能依靠偏置、类别先验和校准规则输出，是性能下限对照，不代表模型仍从输入中获得信息。",
        "- MoE增益为“有MoE指标－无MoE指标”；正值表示 MoE 在该场景更好。",
        "",
        "## 完整指标",
        "",
        "| 模型 | 场景 | Accuracy | Macro-F1 | Weighted-F1 | MAE | Pearson | 相对完整输入下降/pp |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_NAMES:
        for scenario, _ in SCENARIOS:
            row = by_key[(model_name, scenario)]
            model_zh = "有MoE" if model_name == "with_moe" else "无MoE"
            lines.append(
                f"| {model_zh} | {SCENARIO_ZH[scenario]} | {row['accuracy']:.4f} | "
                f"{row['macro_f1']:.4f} | {row['weighted_f1']:.4f} | "
                f"{row['mae']:.4f} | {row['pearson']:.4f} | "
                f"{row['accuracy_drop_percentage_points']:.2f} |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    output_dir = resolve_from_project(args.output_dir, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    moe_checkpoint = resolve_from_project(args.moe_checkpoint, config)
    no_moe_checkpoint = resolve_from_project(args.no_moe_checkpoint, config)

    print(f"Device: {device}")
    print(f"Data: {config['data']['aligned_pkl']}")
    print(f"Output: {output_dir}")
    raw_data = load_aligned_pickle(config["data"]["aligned_pkl"])

    rows = evaluate_checkpoint(
        "with_moe", True, moe_checkpoint, raw_data, config, device
    )
    rows += evaluate_checkpoint(
        "without_moe", False, no_moe_checkpoint, raw_data, config, device
    )
    comparison = make_comparison_rows(rows)

    detailed_csv = output_dir / "完全缺失_有无MoE_完整指标.csv"
    comparison_csv = output_dir / "完全缺失_MoE增益对比.csv"
    json_path = output_dir / "完全缺失_有无MoE_结果.json"
    report_path = output_dir / "完全缺失_有无MoE_消融报告.md"
    save_csv(detailed_csv, rows)
    save_csv(comparison_csv, comparison)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": "whole_modality_complete_removal_stress_test",
                "data_split": "attachment2_test",
                "models": {
                    "with_moe": str(moe_checkpoint),
                    "without_moe": str(no_moe_checkpoint),
                },
                "results": rows,
                "comparison": comparison,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    draw_figures(rows, comparison, output_dir)
    write_report(report_path, rows, comparison)

    print("\nMoE gains")
    for row in comparison:
        print(
            f"{row['scenario']}: Accuracy gain="
            f"{row['moe_accuracy_gain_percentage_points']:+.2f} pp | "
            f"Macro-F1 gain={row['moe_macro_f1_gain_percentage_points']:+.2f} pp"
        )
    print(f"\nDetailed CSV: {detailed_csv}")
    print(f"Comparison CSV: {comparison_csv}")
    print(f"JSON: {json_path}")
    print(f"Report: {report_path}")
    print(f"Figures: {output_dir}")


if __name__ == "__main__":
    main()
