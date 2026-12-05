# 当前论文表 15：保留正常 MLP 输入的线性探针

三个冻结 Transformer（seeds 101、102、103，epoch 1200），在 b 位置读取第一块输出减去 embedding：

`z_b = h_b^(1) - e_b = o_b + MLP(LN(e_b + o_b))`。

普通数据拟合的 Softmax 读取器在遮挡 b 对 a 的首层注意力后直接复用，不重新拟合。

| 普通组合 | 运算组合 | 屏蔽后的运算组合 | 留出普通组合 |
|---:|---:|---:|---:|
| 99.87% | 41.14% | 94.34% | 100.00% |

训练 21,184 个普通样本，验证和独立普通测试各 2,648 个；331 类身份标签。AdamW、学习率 0.01、权重衰减 0.01（仅权重）、batch size 2048、零初始化、100 轮；第 1 轮及每 5 轮用普通验证准确率选取，平分时保留最早状态。三个 seed 对应选定轮次为 60、65、5。完整实现和选轮记录见 `probe_common.py`、`fit_seed*.json`。

注意：`../robustness/` 采用在 MLP 输入中也删除 embedding 的另一种读法，77.44/5.68/70.82/46.18 是历史结果，不是当前论文表 15。两套实验均保留以便追溯。

## 复核与重跑

本目录保留原拟合代码、三套读取器权重及固定探针输入；原始预测已在 [扩展结果](../../../results/extended/toy/toy_linear_probe_20261107/attention_mlp_no_embedding/) 中，避免重复存储。运行：

```bash
python experiments/linear_probe/native_mlp/verify.py
```

需要 NumPy；无需 GPU。验证程序将原始逐项预测与固定测试标签比较，重算 36 个条件，并核对论文表格。

`run.py` 为历史完整拟合程序，会同时计算其他表征和 Ridge 对照；当前表仅使用 `block1_minus_embedding` 的 Softmax 读取 b 列（表征索引 4、目标索引 1）。它依赖 `experiments/transformer_controls/runs/heldout_pairs_seed*/latest.pt` 和对应 datasets。重新拟合时在仓库副本运行 `python experiments/linear_probe/native_mlp/run.py`，需要 CUDA，会写入该副本的本目录；不要用新生成结果覆盖历史归档。仅将原有机器路径改为仓库相对路径，未更改算法。
