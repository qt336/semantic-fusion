"""Make the human-readable summary and verify counts against individual predictions."""
import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
summary = json.loads((root/'summary.json').read_text())
data = json.loads((root/'dataset.json').read_text())
with (root/'predictions.csv').open() as fp:
    predictions = list(csv.DictReader(fp))
vectors = {'attention':'注意力输出 o', 'attention_recomputed_mlp':'去块输入残差，重算 MLP 后的 z',
           'attention_plus_native_mlp':'只去外层残差，保留正常 MLP 输入',
           'normal_minus_embedding':'正常块输出减初始 embedding'}
masks = {'baseline':'不遮挡', 'layer16_only':'只遮第 16 块', 'layers1_16':'遮第 1–16 块'}
for lang, rows in data.items():
    semantic = [r for r in rows if r['split']=='semantic']
    repaired = [r for r in rows if r['split']=='repaired']
    for field in ['a','b']:
        assert Counter(r[field] for r in semantic) == Counter(r[field] for r in repaired)
    assert len(set(tuple(r['ids']) for r in rows)) == len(rows)
assert len(summary) == 18 * len(vectors)
lines = ['# Qwen3-8B 第 16 块的线性探针', '',
         '预测显示序列第二个词元 b 的身份。英文为 25 分类，中文为 65 分类；随机均匀猜测分别为 4.00% 和 1.54%。各行都是固定读出器的 top-1 准确率。', '']
for lang, name in [('en','英文'),('zh','中文')]:
    rows = data[lang]
    counts = Counter(r['split'] for r in rows)
    lines.extend([f'## {name}', '', f'训练 {counts["train"]} 对，验证 {counts["validation"]} 对。分子是读对的词对数，分母是本列独立词对数。', '',
                  '| 读取的向量 | 遮挡 b←a 的范围 | 留出随机配对 | 同词元重配对照 | 原语义组合 |',
                  '|---|---|---:|---:|---:|'])
    for read, label in vectors.items():
        for mask, desc in masks.items():
            cells = []
            for split in ['ordinary','repaired','semantic']:
                filt = dict(language=lang, read=read, mask=mask, split=split)
                group = [p for p in predictions if all(p[k]==v for k,v in filt.items())]
                s, = [p for p in summary if all(p[k]==v for k,v in filt.items())]
                ok = sum(p['b']==p['predicted'] for p in group)
                n = len(group)
                assert ok==s['correct'] and n==s['n']==counts[split]
                cells.append(f'{100*ok/n:.1f}% ({ok}/{n})')
            lines.append('| '+' | '.join([label,desc]+cells)+' |')
    lines.append('')
fully_masked = {}
for row in predictions:
    if row['mask'] == 'layers1_16':
        key = (row['language'], row['read'], row['b'])
        fully_masked.setdefault(key, set()).add(row['predicted'])
assert len(fully_masked) == 90 * len(vectors) and all(len(v) == 1 for v in fully_masked.values())
lines.extend(['## 如何解释', '',
              '在未遮挡条件下，语义组合的 b 比同词元重配对照更难从注意力输出读出，重算 MLP 后也有差距。读取正常块输出减去初始 embedding 时，语义组合的 b 仍有较高准确率，尤其是中文。', '',
              '前缀固定，a 紧挨 b。遮掉全部前 16 块的 b←a 后，到第 16 块为止，a 已经没有可经中间位置传到 b 的因果通路。同一 b 在不同 a 下，四种读出向量对应的探针预测均相同（逐项复核）。因此两组在这个条件下得分相同是设计的结果。遮挡使重算 MLP 的语义组读出率在英文提高，在中文降低；这里测量的是固定探针能否迁移到遮挡后的表示。', ''])
lines.extend(['## 实验口径', '',
              '- 模型是冻结的 Qwen/Qwen3-8B，使用 BF16 权重和 Transformers 4.51.3 的 eager attention。层号从 1 数起。提取实际无逗号提示从开头到 b 的完整前缀。因果注意力下，右侧的题目和 c 不影响 b。原有每种语言 500 条语义题按该前缀去重。',
              '- o 是第 16 块多头注意力经过输出投影的向量。z = o + MLP(RMSNorm(o))，移除了该块的整个输入残差。只去外层残差时读取 o + MLP(RMSNorm(h15 + o))，将正常前向的注意力分支与 MLP 分支输出转为 FP32 后相加。正常块输出减初始 embedding 使用正常前向，从第 16 块输出减去词嵌入，保留前层的更新。',
              '- 每个 b 搭配从原随机组首词候选池抽取的不同 a，产生 32 个训练对、8 个验证对、8 个普通测试对。已知语义对和重配对照都从上述三份数据排除。重配对照在原语义组内置换 a，严格保持两侧词元的边际计数，排除原语义对和重复组合。随机重配仍可能产生熟悉的搭配。',
              '- 所有词对用实际 tokenizer 核实边界；每个 a 和 b 各占一个 token，且在同语言同一位置。按语言和向量各训练一个仿射 Softmax。从未遮挡普通训练集估计均值和标准差。权重和偏置零初始化，AdamW 学习率 0.001、权重衰减 0.01、批量 256、训练 100 轮，以普通验证集 top-1 最高的轮次为准，平手时取交叉熵最低者。遮挡后沿用原来的探针和标准化。',
              '- 遮挡仅将所有头中显示位置 b 对 a 的 attention logit 置为负无穷。运行时抽查目标权重为零，并检查重建的正常第 16 块输出与原生块逐元素相同。这里报告的是单个预训练模型、单次数据划分、限定候选集合的探针读出。', ''])
(root/'results.md').write_text('\n'.join(lines))
