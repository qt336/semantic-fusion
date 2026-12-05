# Qwen3-8B 层 15 线性探针与逗号对照

对应 2026-12-01 论文附录 G、表 18。这里统计探针对第二个成分 b 的分类结果，不是模型生成答案的正确率。

| 语言 | 格式 | 随机：未屏蔽 | 随机：屏蔽 | 语义：未屏蔽 | 语义：屏蔽 |
|---|---|---:|---:|---:|---:|
| 英文 | 原格式 | 99.7% (662/664) | 100.0% (664/664) | 55.7% (49/88) | 100.0% (88/88) |
| 英文 | 逗号 | 100.0% (664/664) | 100.0% (664/664) | 89.8% (79/88) | 100.0% (88/88) |
| 中文 | 原格式 | 97.6% (656/672) | 84.5% (568/672) | 50.0% (53/106) | 80.2% (85/106) |
| 中文 | 逗号 | 99.1% (666/672) | 95.7% (643/672) | 81.1% (86/106) | 96.2% (102/106) |

## 读法与拟合

模型冻结。读取第 15 层（从 0 开始计数）b 位置的 `attention_output + MLP(RMSNorm(layer_input + attention_output))`，去掉这一层的外层残差，保持正常 MLP 输入。不是在 MLP 输入中也删除层输入。

中英文分别拟合一个仿射 Softmax 读取器，目标类别数分别为 108、141。每个 b 有 32 个随机前词用于训练、8 个验证、8 个随机测试。只用未屏蔽的随机组合拟合和选轮。AdamW 学习率 0.001、weight decay 0.01、batch size 256，训练 100 轮，零初始化；每轮按验证正确数最大、交叉熵最小选取状态。完整实现见 [run.py](../layer16_probe/run.py)。

语义测试分别有 88 个英文组合和 106 个中文组合，筛选依据与词义保存在 `../layer16_probe/{english_idioms,chinese_idioms}/`。表中随机组只使用这些语义测试所覆盖目标 b 的独立随机配对。

逗号实验固定样本、标准化与拟合权重。到 b 位置为止，仅插入一个 ASCII 逗号 token（ID 11），a、b 的 token ID 保持不变。屏蔽条件在第 0–15 层全部 heads 中阻断 b 对 a 的注意力。原格式和逗号格式均使用同一读取器，不重新拟合。

## 文件与离线核验

- `en_plain.csv`、`en_comma.csv`、`zh_plain.csv`、`zh_comma.csv`：论文各条件逐项预测、token IDs、归档预测。
- `zh_comma_space.csv`：额外的中文逗号加空格实验，会改变部分 b 的分词；仅保留记录，不计入论文表 18。
- `predictions.csv`、`results.csv`：上述五组运行的合并记录及计数。
- `en_config.json`、`zh_config.json`：实际前缀 token IDs、类别列表、训练划分 SHA-256；已移除机器路径。
- `../layer16_probe/{english_idioms,chinese_idioms}/probe.pt`：实际使用的两个读取器；`split.csv` 为固定训练、验证、测试划分。

从仓库根目录运行，使用 Python 标准库即可：

```bash
python experiments/qwen3_8b/comma_probe/verify.py
```

脚本核对 7,676 条记录，检查独立划分、原格式与归档预测一致、成对实验使用相同样本、a/b 身份与一个逗号 token 的差异，并从预测重算论文 16 个条件。它不会调用模型或改写记录。

## 重新计算

历史运行使用 Transformers 4.51.3、PyTorch 2.3.0+cu121。安装 `requirements.txt`，自行提供官方 `Qwen/Qwen3-8B` 本地快照（包含 tokenizer、config、safetensors 索引与权重分片）。已拟合读取器只需 CPU 加载，特征计算需要 CUDA。运行示例：

```bash
python experiments/qwen3_8b/comma_probe/probe.py en plain --weights /path/to/Qwen3-8B
python experiments/qwen3_8b/comma_probe/probe.py en comma --weights /path/to/Qwen3-8B
python experiments/qwen3_8b/comma_probe/probe.py zh plain --weights /path/to/Qwen3-8B
python experiments/qwen3_8b/comma_probe/probe.py zh comma --weights /path/to/Qwen3-8B
```

输出默认写到 `outputs/qwen_comma_probe/`，可用 `--output` 修改。不修改已归档预测。

若要重新拟合，请在仓库副本中运行 `layer16_probe/refit.py`，它使用已归档划分，不需要重新下载词典：

```bash
python experiments/qwen3_8b/layer16_probe/refit.py en --weights /path/to/Qwen3-8B --output outputs/qwen_refit/en
python experiments/qwen3_8b/layer16_probe/refit.py zh --weights /path/to/Qwen3-8B --output outputs/qwen_refit/zh
```

历史选词与重建划分程序也一并保留；`english_idioms/experiment.py` 需要 WordNet 3.1 词典 tar 归档，`chinese_idioms/experiment.py` 需要 CC-CEDICT gzip 归档。直接复核或从已保存 split 重新拟合无需词典。不同软件/硬件上的重新拟合不保证逐位相同。本次同步只进行了离线核验，没有重新训练或生成模型回答。
