# Semantic Fusion

[高频对子与运算语义解耦：五个 seed 最终结果、完整曲线与线性探针](experiments/frequency_control_domain_012/)

[Transformer 深度与宽度实验：逐 seed 成绩、训练曲线和线性探针](results/extended/toy/transformer_depth_width/)

《Semantic Fusion and Subspace Separation in Language Models: A Hypothesis and Its Predictions》的训练代码、评估数据与实验结果。表 16–17 已更新为与探针共用 194 个语义对子的 Qwen3-8B 检索实验。实验考察语义组合对成分检索的影响，以及注意力干预、循环计算和混合架构如何改变检索表现。

## 从哪里开始

- [Hybrid 卷积身份信息消融](experiments/hybrid_conv_identity/)：五个冻结 checkpoint 的卷积删除、身份替换及路径对照，含全部逐题结果、代码和核验报告。

- [Qwen3-8B 续写与三元组引号实验](experiments/qwen3_completion_quotes_20261230/)：同一批 3,560 题的原问法、直接续写和整体加引号对照，含全部 10,680 个输出、评分记录和运行代码。

- [Qwen3-8B 词对与单成分译文比较](experiments/qwen3_8b_translation_178/components/) 收录 692 条单成分回答。在原提示下，完整回答与单独成分译文完全相同的题数从 2/178 增至 43/178。

- [Qwen3-8B 翻译回答变化率](experiments/qwen3_8b_translation_178/) 收录 178 个词对的原始提示、三组回答和复核脚本。相对未遮挡回答，遮挡词对时有 165 题文字发生变化，换行符对照下有 60 题发生变化。

- [四成分检索实验](experiments/four_constituents/) 收录 Qwen3-8B 的中英文逐题作答、位置对照、逗号与注意力干预，以及 15 个 Toy Model 检查点的复测结果和复算代码。

- [Qwen3-8B 新版检索结果与完整数据](experiments/qwen3_8b_semantic_194/) 使用 3,880 道配对题，涵盖原句、前 16 层遮挡和加逗号三种条件。

- [扩展实验结果与逐题下载](results/extended/) 中的[中英文成绩表](results/extended/#中英文结果速查)默认仅计入明确报零且无思考块的回答。GPT‑5 minimal、DeepSeek V4 Pro 、DeepSeek V4.1 Flash 1017、Qwen3.7 Flash 和 Qwen3.8 Max-0902 原测试按历史口径单列。另列 DeepSeek 两组开启思考的 `high` 对照成绩。该目录也收录分词核验及 toy model 补充结果。

- [复现实验](REPRODUCING.md) 包含环境配置、训练命令、评分和离线验证步骤。
- [实验结果](RESULTS.md) 汇总各组结果，按论文表号链接到对应文件。
- [数据来源](PROVENANCE.md) 区分历史实验、重建实现和后续重训，并列出缺失的原始记录。

| 实验 | 代码或结果 |
|---|---|
| Transformer、Hybrid 和注意力干预 | [原补充代码](supplementary/)、[Hybrid 五个种子的历史汇总](experiments/toy_hybrid/results.md)、[Transformer 种子 106–110](experiments/transformer_seeds106_110/)、[Hybrid 种子 104 重训](experiments/hybrid_seed104_rerun/) |
| 循环 Transformer | [4 层循环 2 次](experiments/loop_transformer_4x2/)、[4 层循环 3 次](experiments/loop_transformer_4x3/) |
| 留出普通组合与线性探针 | [训练与对照](experiments/transformer_controls/)、[当前论文探针](experiments/linear_probe/native_mlp/)、[历史敏感性分析](experiments/linear_probe/robustness/) |
| 三款 API 模型的中英文检索 | [固定输入、调用和评分](supplementary/llm/)、[筛后逐题回复与评分](results/llm/) |
| Qwen3-8B 层 15 线性探针与逗号对照 | [结果、逐项预测和复核](experiments/qwen3_8b/comma_probe/)、[训练代码及拟合权重](experiments/qwen3_8b/layer16_probe/) |
| Qwen3-8B 历史干预和控制实验 | [29,000 条生成记录与核验代码](experiments/qwen3_8b/) |
| 论文表格与逐运行汇总 | [20 张表及索引](results/paper_tables/)、[24 次运行的指标 CSV](results/toy_runs.csv) |

在仓库根目录运行以下命令，可用已保存的预测与评分核对结果，无需训练或调用模型 API。

```bash
python -m pip install numpy
python -X utf8 verify_results.py
python -X utf8 experiments/qwen3_8b_semantic_194/verify.py
python -X utf8 experiments/qwen3_8b/verify_results.py
```
