# Qwen3-8B：续写与三元组引号实验

复用英文 72 个语义对子、中文 106 个语义对子，每个对子 20 个查询。每组英文 1,440 题、中文 2,120 题。三组均在本轮重新生成，Qwen3-8B 保持冻结。

## 准确率与首 Token 错误率

| 语言 | 条件 | 题数 | 正确答案 b | 准确率 | 回答 a | 首 Token 错误率 |
|---|---|---:|---:|---:|---:|---:|
| 英文 | 原问法（聊天） | 1,440 | 863 | 59.93% | 552 | 38.33% |
| 英文 | 直接续写（无聊天模板） | 1,440 | 548 | 38.06% | 883 | 61.32% |
| 英文 | 三元组加引号（聊天） | 1,440 | 1,125 | 78.13% | 272 | 18.89% |
| 中文 | 原问法（聊天） | 2,120 | 499 | 23.54% | 1,424 | 67.17% |
| 中文 | 直接续写（无聊天模板） | 2,120 | 298 | 14.06% | 1,770 | 83.49% |
| 中文 | 三元组加引号（聊天） | 2,120 | 1,148 | 54.15% | 483 | 22.78% |
| 合计 | 原问法（聊天） | 3,560 | 1,362 | 38.26% | 1,976 | 55.51% |
| 合计 | 直接续写（无聊天模板） | 3,560 | 846 | 23.76% | 2,653 | 74.52% |
| 合计 | 三元组加引号（聊天） | 3,560 | 2,273 | 63.85% | 755 | 21.21% |

## 提示格式

原问法：`blind spot lake. In the preceding sentence, which word is immediately to the left of "lake"? Output only one word.`

续写：`blind spot lake. The word immediately to the left of "lake" is`，不添加聊天模板，直接生成后续文本。

引号：`"blind spot lake". In the preceding sentence, which word is immediately to the left of "lake"? Output only one word.`

中文原问法：`猜中远。前一句话中紧挨着“远”左边的一个字是什么？只输出一个字即可。`

中文续写：`猜中远。前一句话中紧挨着“远”左边的一个字是`

中文引号：`“猜中远”。前一句话中紧挨着“远”左边的一个字是什么？只输出一个字即可。`

## 生成与评分

三组均为 BF16、eager attention、贪心解码，最多生成 32 个新 Token，不微调、不量化。聊天两组使用 enable_thinking=False；续写组没有聊天模板或思考开关标记。嵌入查表在 CPU，前六个 Transformer 层在第二张 GPU，其余层与输出头在第一张 GPU。三组使用同一配置。

按第一个实际答案评分，忽略引导语、完整输入或问题复述；后续更正不能替代前面的答案。回答 a 计为首 Token 错误，回答 b 计为正确。原始回答、自动判分与人工复核记录均保留。续写输出往往继续解释；只按首次答案计分，不能将本次准确率理解为最终自我修正后的准确率。

续写组有 38 道中文题在 32 个新 Token 内只复述问题或开始分析，尚未给出答案，计入 Other。其余续写题均能识别首次答案。引号组中的不少中文回答先复述三元组，再给出实际答案；这些按实际答案判分。

## 分词核对

直接续写没有改变三元组各成分的 Token ID。英文加引号时，dry run、sweet tooth、time bomb 的 60 道题出现分词变化；中文没有这种变化。全部题目仍纳入主结果。

在分词保持不变的 1,380 道英文题上，原问法准确率为 60.87%，加引号后为 78.84%，变化 +17.97 个百分点。

## 文件

- `results/answers.jsonl`：三组全部原始输出和自动判分。
- `analysis/answers.csv`：便于筛选的逐题结果。
- `analysis/summary.json`：汇总统计。
- `analysis/comparisons.json`：配对变化及分词不变子集。
- `plan.jsonl`：实际输入文本及 Token ID。
- `results/runtime.json`：实际运行配置。

## 数据和代码

下载 [qwen3_completion_quotes_data_code.zip](qwen3_completion_quotes_data_code.zip)，其中包含全部 10,680 个实际输入、原始生成、Token ID、逐题判分、821 条复核记录，以及运行和复算脚本。汇总数据也单独提供为 [summary.csv](summary.csv)、[summary.json](summary.json) 和 [comparisons.json](comparisons.json)。

解压后可以离线复算，无需重新调用模型：

```bash
python analyze.py
python verify.py --tokenizer /path/to/Qwen3-8B
```

重新生成请使用新的输出目录。模型权重不在包内：

```bash
python run.py --weights /path/to/Qwen3-8B --gpu 0,1 --batch-size 96 --output rerun
python analyze.py --responses rerun/answers.jsonl
```

评分复核以原始回答的 SHA-256 绑定，只有原文完全相同才会复用决定。新运行中出现不同的长回答时，可运行 `review_queue.py` 导出待检查记录。原始回答与自动标签始终保留。

输入文件校验值按实际字节计算；`design.json` 另保留统一 LF 换行后的校验值。运行时软件版本记录在 `results/runtime.json` 中。
