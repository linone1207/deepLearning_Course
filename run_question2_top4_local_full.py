from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PYTHON = Path(r"S:\Anaconda\envs\huaweibei\python.exe")
DEFAULT_ALIGNED_PKL = Path(
    r"E:\huaweibei_e\E题数据\附件2-数据集特征文件\aligned_50.pkl"
)
DEFAULT_ATTACHMENT3_DIR = Path(
    r"E:\huaweibei_e\E题数据\附件3-模态缺失特征样本\对齐版本"
)
DEFAULT_BERT = Path(
    r"C:\Users\linone\.cache\huggingface\hub\models--bert-base-uncased"
    r"\snapshots\86b5e0934494bd15c9632b12f734a8a67f723594"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use the existing seed-2026, 6-expert, Top-k=4 checkpoint to "
            "rebuild validation figures 01-05 and Attachment 3 figure 06."
        )
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--python",
        type=Path,
        default=DEFAULT_PYTHON,
        help="Python executable used to run build_local_question2_results.py.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.autodl.v4_top4.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "v4_top4_full_pipeline"
            / "with_moe"
            / "best_model.pt"
        ),
    )
    parser.add_argument("--aligned-pkl", type=Path, default=DEFAULT_ALIGNED_PKL)
    parser.add_argument("--attachment3-dir", type=Path, default=DEFAULT_ATTACHMENT3_DIR)
    parser.add_argument("--bert-model", type=Path, default=DEFAULT_BERT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "question2_local_results_top4",
    )
    return parser.parse_args()


def require_file(path: Path, purpose: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    return path


def require_dir(path: Path, purpose: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"Missing {purpose}: {path}")
    return path


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    python = require_file(args.python, "Python executable")
    builder = require_file(
        PROJECT_ROOT / "build_local_question2_results.py",
        "complete local result builder",
    )
    config = require_file(args.config, "Top-4 config")
    checkpoint = require_file(args.checkpoint, "Top-4 best_model checkpoint")
    aligned_pkl = require_file(args.aligned_pkl, "Attachment 2 aligned dataset")
    attachment3_dir = require_dir(args.attachment3_dir, "Attachment 3 aligned directory")
    bert_model = require_dir(args.bert_model, "local BERT model")
    output_dir = args.output_dir.resolve()

    command = [
        str(python),
        "-u",
        str(builder),
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--device",
        args.device,
        "--output-dir",
        str(output_dir),
        "--bert-model",
        str(bert_model),
        "--aligned-pkl",
        str(aligned_pkl),
        "--attachment3-dir",
        str(attachment3_dir),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        "0",
    ]

    print("=" * 78)
    print("Question 2 local complete result workflow")
    print("seed=2026 | experts=6 | top_k=4")
    print("validation figures 01-05 + Attachment 3 prediction and figure 06")
    print(f"output={output_dir}")
    print("=" * 78)
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    expected_figures = (
        "01_missing_rate_line.png",
        "02_missing_type_heatmap.png",
        "03_missing_position_bar.png",
        "04_validation_confusion_matrix.png",
        "05_validation_intensity_scatter.png",
        "06_attachment3_distribution.png",
    )
    figures_dir = output_dir / "figures"
    missing = [name for name in expected_figures if not (figures_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Result generation ended but figures are missing: {missing}")

    prediction_csv = output_dir / "predictions" / "attachment3_predictions.csv"
    if not prediction_csv.is_file():
        raise RuntimeError(f"Missing Attachment 3 prediction CSV: {prediction_csv}")

    print("\nAll expected figures were generated:")
    for name in expected_figures:
        print(f"  [OK] {figures_dir / name}")
    print(f"  [OK] {prediction_csv}")
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()

