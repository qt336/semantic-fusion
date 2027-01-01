# Hybrid convolution identity ablations

[完整中文实验报告](REPORT_zh.md) · [五个 seed 汇总](pooled_all.csv) · [排除异常末轮 seed 104 的汇总](pooled_four.csv)

原五个 hybrid checkpoint 的冻结前向干预：删除或替换第一层卷积将 b 传到后续两个位置的 V 信息，检验其是否参与前驱检索。没有重新训练模型。这是 toy hybrid 的独立机制实验，不是 Kimi K3 的实验。

| 语义组条件 | 检索正确率 | 首 Token 错误 |
|---|---:|---:|
| 原模型 | 79.66% | 11.33% |
| 删除向后传递的 b 的卷积 V 信息 | 13.31% | 62.07% |

把该 V 信息换成输入中不存在的符号 d 后，20.68% 的语义题直接回答 d。两个不同替换身份的逐题结果均保留。原输入条件下，干预没有改变 b 位置全部四层的隐藏状态；V 干预没有改变对应卷积 Q/K。

每个 seed 有 7,680 道语义题和 7,680 道逐题匹配的随机题，五个 seed 各组共 38,400 题。随机组只将原序列中的 a 替换为未出现的普通符号，保持 b、查询、位置和 3–6 个符号的记忆长度不变。其基线正确率是 92.62%，不是论文中固定三个符号的 x 1 y / x 2 y 对照，也不是探针解码准确率。删除同一通道后随机组正确率为 28.87%，说明该路径也参与普通检索。

全部 checkpoint 均为 epoch 1,200 / step 60,000。Seed 104 的该轮处于既有记录中的损失峰值；因此同时给出全部五个和其余四个模型的结果，不把论文中该 seed 的第 1,175 轮行为记录混入本次测试。

这些结果支持卷积通道携带并参与读取 b 的身份信息，但不能单独确认另一个检索子空间已经发生语义融合。身份替换效应也存在明显的 seed 差异，详见报告。

## 文件

- `run.py`：原始主实验代码，13 个条件；与运行日志的代码 SHA-256 一致。
- `followup.py`：9 个条件的路径分解和全部四层 b 状态不变检查；复用 `run.py`。
- `results/`、`followup/`：每个 seed 的全部输入、位置、替换符号、逐题预测、b/d 概率、检查日志及汇总。两次运行部分条件重复，不能把所有预测计数当成独立题数。
- `analyze.py`：从逐题数组复算计数，核对两次运行的共同条件，生成报告和汇总。
- `input_archive/`：原模型实现、原语义输入及历史预测、预期 checkpoint 哈希。模型权重不包含在此次上传中。
- `verification.json`：本地复核结果及具体身份替换例子。
- `MANIFEST.sha256`：本目录文件校验清单。

## 离线复核

只复算已保存的结果不需要 GPU 或模型权重：

```bash
cd experiments/hybrid_conv_identity
python -m pip install numpy pandas
python -X utf8 analyze.py
```

程序核验 1,689,600 条预测记录，包括重复运行的对照条件；原始独立测试题为 38,400 道语义题及 38,400 道匹配随机题。

## 重新前向运行

另行提供原五个模型的 `hybrid_models_epoch1200.zip`，放在 `input_archive/` 下。ZIP 成员必须为 `hybrid_seed101/epoch1200.pt` 至 `hybrid_seed105/epoch1200.pt`；每个文件含 `epoch`、`step`、`model`。其 SHA-256 见 `input_archive/checkpoint_hashes.json`。请使用新输出目录：

```bash
python run.py --archive input_archive --output rerun_main --batch 256
python followup.py --archive input_archive --output rerun_followup --batch 256
```

原运行使用 PyTorch 2.3.0+cu121、float32、关闭 TF32、math SDPA。与历史 TF32 运行相比，38,400 道语义题中有 4 个基线答案不同；本次所有干预均与同一精度、同一输入的本次基线比较。

`followup/protocol.json` 保留原始运行记录，其中 `script_sha256` 指向被复用的 `run.py`，`scope` 是该核心程序的通用文字；额外的 source-a 对照及全层检查实际由 `followup.py` 实现。完整脚本哈希均由本目录清单覆盖。

NPZ 的 `<group>_<pair>_predictions` 第一轴按对应 `protocol.json` 的 `variants` 排序；`group` 为 `semantic` 或 `random_a`，`pair` 为 0、1、2。`positions` 两列分别是输入数组中 b 的位置和用于生成答案的查询位置，均从 0 开始。`donor1`、`donor2` 是两次替换身份。`p_donor1` 始终表示第一个替换符号的概率，包括 `swap2` 条件；该条件的 donor 命中率则按第二个符号计算。`full_b_swap` 会改变输入 b，因此该条件的 `correct` 列只表示回答原 b 的比例，回答新正确前驱 d 的比例在 `donor` 列中。
