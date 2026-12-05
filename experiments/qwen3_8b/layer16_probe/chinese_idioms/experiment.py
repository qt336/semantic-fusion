"""Evaluate conventional nonliteral Chinese pairs with the same readout as the English experiment."""
import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE))
from english_idioms.experiment import read_csv, save_csv, score_pairs
from run import SOURCE


def prepare(weights, dictionary):
    with gzip.open(dictionary,'rt') as source:
        entries = {m[1] for line in source if (m:=re.match(r'\S+ (\S+) \[',line))}
    tokenizer=Tokenizer.from_file(str(weights/'tokenizer.json'))
    archived=[r for line in SOURCE.read_text().splitlines() if
              (r:=json.loads(line))['language']=='zh' and r['three_aligned_tokens']]
    template=next(r for r in archived if r['group']=='semantic')
    prefix=template['input_ids'][:10]
    def encode(a,b,c):
        if len({a,b,c})!=3:
            return None
        prompt=f'只看开头的这个序列：{a}{b}{c}。在这个序列中，紧挨着“{c}”左边的一个字是什么？只输出一个字即可。'
        text=template['rendered_prompt'].replace(template['prompt'],prompt)
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        pieces=[tokenizer.encode(x,add_special_tokens=False).ids for x in (a,b,c)]
        if any(len(x)!=1 for x in pieces):
            return None
        triple=[x[0] for x in pieces]
        if ids[:14]!=prefix+triple+[template['input_ids'][13]]:
            return None
        return triple
    previous={}
    for r in archived:
        if r['group']=='semantic':
            previous.setdefault((r['a'],r['b']),r)
    rows=[]
    def add(split,a,b,c,ids):
        rows.append(dict(split=split,a=a,b=b,c=c,a_id=ids[0],b_id=ids[1],c_id=ids[2]))
    for (a,b),r in previous.items():
        ids=encode(a,b,r['c'])
        assert ids==r['input_ids'][10:13]
        add('previous',a,b,r['c'],ids)
    used={r['a']+r['b'] for r in json.loads((BASE/'dataset.json').read_text())['zh']}
    strong=read_csv(HERE/'candidates.tsv','\t')
    included,excluded=[],[]
    for r in strong:
        w=r['phrase']
        ids=encode(*w,'湖') if len(w)==2 else None
        reason=('非双字词条' if len(w)!=2 or w not in entries else '与原探针数据重合' if w in used
                else '实际模板中没有逐字分为三 token' if ids is None else '')
        if reason:
            excluded.append(dict(**r,reason=reason))
        else:
            add('idioms',*w,'湖',ids)
            included.append(r)
    save_csv(HERE/'pairs.csv',included)
    if excluded:
        save_csv(HERE/'excluded.csv',excluded)
    reserved={(r['a'],r['b']) for r in rows}
    assert len(reserved)==len(rows)
    leaders=sorted({r['a'] for r in archived if r['group']=='random'})
    rng=np.random.default_rng(20261125)
    for b in sorted({r['b'] for r in rows}):
        choices=[(a,ids) for a in leaders if (a,b) not in reserved and a+b not in entries
                 and (ids:=encode(a,b,'湖')) is not None]
        assert len(choices)>=48,(b,len(choices))
        for n,index in enumerate(rng.permutation(len(choices))[:48]):
            a,ids=choices[index]
            add('train' if n<32 else 'validation' if n<40 else 'random',a,b,'湖',ids)
    assert len(rows)==len({(r['a_id'],r['b_id']) for r in rows})
    save_csv(HERE/'split.csv',rows)
    (HERE/'dictionary_sha256.txt').write_text(hashlib.sha256(dictionary.read_bytes()).hexdigest()+'\n')
    return rows,prefix


def report_md(report):
    strong=read_csv(HERE/'pairs.csv')
    summary=report['rows']
    lines=['# Qwen3-8B 中文惯用整体义探针','','每个新词有事先指定并按 CC-CEDICT 核查的惯用义或比喻义；题目仅显示词元，不提示释义。Qwen 实际无逗号模板中每字一个 token，所有新题第三个字固定为“湖”。每个不同前缀只计一次。','',
           f'模型冻结；用同一个 {report["labels"]} 分类探针评估原有组合与新组。读取第 15 层在 b 位置的注意力输出与正常 MLP 输出之和，屏蔽在第 0–15 层进行。随机前字取自原随机组候选池；排除词典中的成词组合和语义测试对。每个目标字分别用 32/8/8 个随机搭配训练、验证、测试。','',
           '| 测试组 | 目标字数 | 未遮挡 | 遮挡第 0–15 层 |','|---|---:|---:|---:|']
    for split,title in [('random','全部随机'),('previous','原有组合'),('idioms','新整体义组')]:
        s,m=[r for r in summary if r['split']==split]
        cells=[f"{r['correct']/r['total']:.1%}（{r['correct']}/{r['total']}）" for r in [s,m]]
        lines.append(f"| {title} | {s['targets']} | "+' | '.join(cells)+' |')
    k,n=report['matched_random_correct'],report['matched_random_n']
    lines.extend(['',f'新组同目标字的留出随机对照为 {k}/{n}（{k/n:.1%}）。有多个关联词义的输入没有消歧；“整体义”描述入选依据，不代表模型一定采用了该释义。遮挡相邻 a 到 b 的全部前 16 层边后，相同 b 不能再受 a 影响。','',
                  '[词典来源：CC-CEDICT，MDBG，2026-11-24 版](https://www.mdbg.net/chinese/dictionary?page=cc-cedict)','',
                  '## 逐词释义','','| 词 | 所选整体义 |','|---|---|'])
    lines.extend(f"| {r['phrase']} | {r['meaning_zh']} |" for r in strong)
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('dictionary',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    rows,prefix=prepare(args.weights,args.dictionary)
    print(Counter(r['split'] for r in rows),flush=True)
    if not args.prepare_only:
        torch.set_num_threads(2)
        report_md(score_pairs(args.weights,rows,prefix,HERE))
