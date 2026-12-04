from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "代码"
RESULTS = ROOT / "表格"

required = [
    CODE / "train.py",
    CODE / "predict_attachment3.py",
    CODE / "q2" / "data.py",
    CODE / "q2" / "model.py",
    CODE / "q2" / "model_v4.py",
    CODE / "q2" / "metrics.py",
    CODE / "config.v4_top4.json",
    CODE / "config.v4_top4.no_moe.json",
    RESULTS / "附件3预测" / "附件3测试集预测结果.csv",
]

missing = [str(path) for path in required if not path.exists()]
if missing:
    raise FileNotFoundError("提交包缺少文件：\n" + "\n".join(missing))

prediction_path = required[-1]
with prediction_path.open("r", encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
if len(rows) != 30:
    raise ValueError(f"附件3预测应有30条，实际为{len(rows)}条")
needed_columns = {
    "sample_id",
    "predicted_label",
    "predicted_intensity",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
}
if not rows or not needed_columns.issubset(rows[0]):
    raise ValueError("附件3预测CSV缺少必要字段")

charts = [
    path
    for path in RESULTS.rglob("*")
    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".svg"}
]
if charts:
    raise ValueError("结果数据目录不应包含图表：\n" + "\n".join(map(str, charts)))

print("提交包检查通过")
print(f"附件3预测：{len(rows)}条")
print("结果数据目录：未发现PNG/PDF/SVG等图表文件")
