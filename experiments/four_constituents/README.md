# 四成分前驱检索实验

在熟悉的组合 `a b` 前加一个干扰项 `d`，再问 `d a b Q` 中紧挨着 `Q` 左边的成分。正确答案是 `b`。这样，表达式的首成分 `a` 和整段输入的首成分 `d` 就处在不同位置。重配条件只将 `a` 换成 `x`，保持 `d`、`b`、`Q` 和提问方式不变。

## Qwen3-8B

| 语言 | 每个条件题数 | 原配答对 | 重配答对 | 原配答第二位 | 重配答第二位 | 原配加单逗号答对 | 原配遮挡答对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 英文 | 1,440 | 62.92% | 89.65% | 32.92% | 7.71% | 96.67% | 85.35% |
| 中文 | 2,120 | 42.41% | 74.29% | 38.30% | 10.19% | 89.25% | 58.87% |

各项均以该条件下的全部题目为分母。第二位在原配中为 `a`，在重配中为 `x`。单逗号插在 `a` 与 `b` 之间。遮挡阻断第 0–15 层中 `b` 对 `a` 的注意力。

原配比重配更常误答第二位，英文相差 25.21 个百分点，中文相差 28.11 个百分点。将干扰项移到末尾后，错误分布明显改变。Toy Model 的部分等频对照也出现了高比例的首成分错误，单凭这类错误还不能确定模型读出了组合的整体意义。

## 数据与复算

- [中文实验报告](Four_constituents_zh.md) 涵盖实验设计、配对区间、位置对照、注意力遮挡和 15 个 Toy Model 检查点的复测。
- 主实验的 [11 种条件汇总](tables/summary.csv)、[配对差值](tables/paired_effects.csv)、[39,160 条原始作答与评分](tables/answers.csv)和[评分复核记录](tables/audit.csv)。最终标签见 `code` 列，初始标签见 `old` 列。
- 将干扰项移到末尾的[汇总](tables/suffix_summary.csv)与 [7,116 条逐题作答](tables/suffix_answers.csv)。
- Toy Model 的[分组与逐种子结果](tables/toy_all.csv)、[逐对子结果](tables/toy_each_pair.csv)和[检查点校验值](tables/toy_hashes.csv)。
- [完整四成分数据与代码包](Four_constituents_data_code.zip) 包含生成记录、题目、复算脚本、分组预测、全部表格和 SHA-256 校验清单。模型权重另需提供，仅复算表格无需权重或 API。

解压后在包内目录使用 Python 3.10 或更新版本并安装 NumPy，依次运行以下命令。

```bash
python -X utf8 analyze.py
python -X utf8 suffix_stats.py
python -X utf8 toy_stats.py
```

压缩包 SHA-256 为 `8a4ddf6848765afb49ae52e434cbbdde4264115e4f553ccac5de4b841d828053`。
