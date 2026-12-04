# 第二问代码说明

本目录保存模态局部缺失鲁棒预测模型的训练、评价和附件3推理代码。为控制全部附件大小，正式提交不附带约30MB的训练权重；运行时先训练，再使用生成的最佳权重推理。

```bash
python train.py --config config.v4_top4.json --device cuda
python predict_attachment3.py --config config.v4_top4.json --checkpoint runs/q2_v4_top4_with_moe/best_model.pt --device cuda --output ../表格/附件3预测/附件3测试集预测结果_复现.csv
```

附件2 `aligned_50.pkl` 放入 `data/附件2-数据集特征文件`，附件3对齐特征放入 `data/附件3-模态缺失特征样本/对齐版本`。附件3推理还需BERT模型；路径和离线设置见配置与环境说明。完整训练、鲁棒性评估、消融及灵敏度分析见 `完整运行说明.md`。

“表格”目录保留30条附件3全量预测、验证集性能、局部缺失规律、消融和错误归因。附件3无真实标签，不报告其真实Accuracy、F1、MAE或Pearson。
