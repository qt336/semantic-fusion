"""Test independently selected lexicalized senses on a common expanded-label reader."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import Backbone, READS, SOURCE, fit
from english_expansion.extend import wordnet_terms


def read_csv(path, delimiter=','):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def save_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare(weights, archive):
    tok = Tokenizer.from_file(str(weights/'tokenizer.json'))
    terms = wordnet_terms(archive)
    archived = [r for l in SOURCE.read_text().splitlines() if
                (r := json.loads(l))['language']=='en' and r['three_aligned_tokens']]
    template = next(r for r in archived if r['display']=='ice cream lake')
    prefix = template['input_ids'][:8]
    def encode(a,b):
        if len({a,b,'lake'})!=3:
            return None
        text = template['rendered_prompt'].replace('ice cream lake',f'{a} {b} lake',1)
        encoded = tok.encode(text, add_special_tokens=False)
        ids = [tok.encode(' '+s, add_special_tokens=False).ids for s in (a,b,'lake')]
        if any(len(v)!=1 for v in ids):
            return None
        triple = [v[0] for v in ids]
        if encoded.ids != prefix + triple + template['input_ids'][11:]:
            return None
        return triple
    baseline = read_csv(HERE.parent/'english_expansion'/'pairs.csv')
    strong = read_csv(HERE/'candidates.tsv','\t')
    rows = []
    def add(split,a,b,ids):
        rows.append(dict(split=split,a=a,b=b,a_id=ids[0],b_id=ids[1],c_id=ids[2]))
    for r in baseline:
        ids = encode(r['a'],r['b'])
        assert ids and ids[:2]==[int(r['a_id']),int(r['b_id'])]
        add('previous',r['a'],r['b'],ids)
    for r in strong:
        a,b = r['phrase'].split()
        assert r['wordnet31_noun_offset'] in terms[a+'_'+b], r
        ids = encode(a,b)
        assert ids, r
        add('idioms',a,b,ids)
    reserved = {(r['a'],r['b']) for r in rows}
    assert len(reserved)==len(rows)
    rng=np.random.default_rng(20261125)
    leaders=sorted({r['a'] for r in archived if r['group']=='random'})
    for b in sorted({r['b'] for r in rows}):
        choices=[a for a in leaders if (a,b) not in reserved and a+'_'+b not in terms and encode(a,b)]
        for i,a in enumerate(rng.choice(choices,48,replace=False)):
            add('train' if i<32 else 'validation' if i<40 else 'random', a,b,encode(a,b))
    assert len({(r['a_id'],r['b_id']) for r in rows})==len(rows)
    save_csv(HERE/'split.csv',rows)
    return rows,prefix


def score_pairs(weights,rows,prefix,outdir):
    labels=sorted({r['b'] for r in rows})
    ys=torch.tensor([labels.index(r['b']) for r in rows])
    idx={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ['train','validation','random','idioms','previous']}
    model=Backbone(weights,'cuda:0')
    feature=READS.index('attention_plus_native_mlp')
    test=idx['random']+idx['idioms']+idx['previous']
    output=[]
    for mode,which in [('baseline',list(range(len(rows)))),('layers1_16',test)]:
        chunks=[]
        for j in range(0,len(which),32):
            sequences=[prefix+[rows[i]['a_id'],rows[i]['b_id']] for i in which[j:j+32]]
            chunks.append(model.read(sequences,mode,j==0)[:,feature])
        x=torch.cat(chunks)
        if mode=='baseline':
            state=fit(x[idx['train']],ys[idx['train']],x[idx['validation']],ys[idx['validation']],'cuda:0')
            torch.save(dict(**state,labels=labels),outdir/'probe.pt')
            x=x[test]
        logits=torch.nn.functional.linear((x-state['mean'])/state['sd'],state['weight'],state['bias'])
        for i,k in zip(test,logits.argmax(1).tolist()):
            r=rows[i]
            output.append(dict(split=r['split'],a=r['a'],b=r['b'],condition=mode,prediction=labels[k]))
    save_csv(outdir/'predictions.csv',output)
    summary=[]
    for split in ['random','previous','idioms']:
        for mode in ['baseline','layers1_16']:
            group=[r for r in output if r['condition']==mode and r['split']==split]
            counts=Counter(r['b'] for r in group)
            correct=sum(r['b']==r['prediction'] for r in group)
            summary.append(dict(split=split,condition=mode,correct=correct,total=len(group),targets=len(counts)))
    probes=[r for r in output if r['split']=='random' and r['condition']=='baseline']
    targets={r['b'] for r in rows if r['split']=='idioms'}
    matched=[r for r in probes if r['b'] in targets]
    matched_ok=sum(r['b']==r['prediction'] for r in matched)
    report={'labels':len(labels),'rows':summary,'matched_random_correct':matched_ok,'matched_random_n':len(matched),
            'selected_epoch':state['epoch'],'candidate_sha256':hashlib.sha256((outdir/'candidates.tsv').read_bytes()).hexdigest()}
    (outdir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    return report


def evaluate(weights,rows,prefix):
    report = score_pairs(weights,rows,prefix,HERE)
    summary = report['rows']
    matched_ok, matched_n = report['matched_random_correct'], report['matched_random_n']
    lines=['# 英文强语义组合：固定整体义','',
           '新选词组各有一条明确的非字面、转喻或惯用义。下方中文说明对应 WordNet 3.1 的具体名词义项。词表在读出前确定，与原 207 对完全分开。每个实际提示的 a、b、c 各占一个 token，c 固定为 lake。提示未提供释义，也没有指定哪种理解。','',
           f'同一个 {report["labels"]} 分类探针同时评估新旧两组。Qwen3-8B 冻结。读出层为索引 15，只去外层残差，保留正常 MLP 输入。训练/验证/留出随机对照按每个目标词 32/8/8 个随机前词分割，排除词典名词搭配及测试词组。训练和选轮只使用未遮挡的普通搭配；采用原实验的优化方法。','',
           '| 组别 | 不同 b | 不同词组 | 未遮挡 | 遮第 0–15 层 |','|---|---:|---:|---:|---:|']
    for split,title in [('random','随机配对'),('previous','之前 207 对'),('idioms','新增整体义组')]:
        s,m=[r for r in summary if r['split']==split]
        lines.append(f"| {title} | {s['targets']} | {s['total']} | "+' | '.join(f"{r['correct']/r['total']:.1%} ({r['correct']}/{r['total']})" for r in (s,m))+' |')
    lines.extend(['',f'限制到新增整体义组所含目标词的留出随机对照，未遮挡读对 {matched_ok}/{matched_n}（{matched_ok/matched_n:.1%}）。新旧组的目标词分布不同。语义强度为按义项选取的定性标准，无独立评分。遮挡全部前 16 层时相同 b 不再受 a 影响。','',
                  '## 新增词组与所选整体义','','| 词组 | 整体义 | WordNet 3.1 名词义项编号 |','|---|---|---|'])
    for r in read_csv(HERE/'candidates.tsv','\t'):
        lines.append(f"| {r['phrase']} | {r['meaning_zh']} | {r['wordnet31_noun_offset']} |")
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('weights',type=Path)
    parser.add_argument('wordnet',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows,prefix=prepare(args.weights,args.wordnet)
    print(Counter(r['split'] for r in rows),flush=True)
    if not args.prepare_only:
        evaluate(args.weights,rows,prefix)
