"""Extend only the English semantic test, keeping the original fitted probe fixed."""
import argparse
import csv
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from run import Backbone, READS, SOURCE

FEATURE = 'attention_plus_native_mlp'


def wordnet_terms(archive):
    terms = defaultdict(list)
    with tarfile.open(archive) as tar:
        for raw in tar.extractfile('dict/data.noun'):
            if raw.startswith(b' '):
                continue
            fields = raw.decode().split('|')[0].split()
            for lemma in fields[4:4 + 2 * int(fields[3], 16):2]:
                terms[lemma].append(fields[0])
    return terms


def write_rows(name, rows):
    with (HERE/name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def make_items(weights, archive):
    rows = json.loads((BASE/'dataset.json').read_text())['en']
    original = {(r['a'],r['b']):r for r in rows if r['split']=='semantic'}
    seen = {(r['a'],r['b']):r['split'] for r in rows}
    examples = defaultdict(list)
    for line in SOURCE.read_text().splitlines():
        r = json.loads(line)
        if r['language']=='en' and r['group']=='semantic':
            examples[r['b']].append(r)
    tok = Tokenizer.from_file(str(weights/'tokenizer.json'))
    terms = wordnet_terms(archive)
    candidates = {}
    for line in (HERE/'candidates.txt').read_text().splitlines():
        b, first = line.split(':')
        for a in first.split():
            assert (a,b) not in candidates
            candidates[a,b] = terms.get(f'{a}_{b}', [])
    assert not original.keys() & candidates.keys()
    accepted, skipped = [], []
    for a,b in [*original,*candidates]:
        new = (a,b) in candidates
        reason = None
        if new and not candidates[a,b]:
            reason = 'absent from WordNet lower-case noun lemmas'
        if new and (a,b) in seen:
            reason = 'already present in '+seen[a,b]
        template = next(r for r in examples[b] if r['c'] not in (a,b))
        display = f"{a} {b} {template['c']}"
        text = template['rendered_prompt'].replace(template['display'],display,1)
        enc = tok.encode(text, add_special_tokens=False)
        start = text.index(display)
        spans = [(start,start+len(a)), (start+len(a)+1,start+len(a)+1+len(b)),
                 (start+len(a)+len(b)+2,start+len(display))]
        indices = []
        for left,right in spans:
            overlap = [i for i,(l,r) in enumerate(enc.offsets) if l<right and r>left]
            if len(overlap)!=1 or enc.offsets[overlap[0]][1]!=right:
                reason = reason or 'not aligned'
                break
            indices.append(overlap[0])
        if reason is None:
            assert indices==[8,9,10]
            assert enc.ids[:8] == template['input_ids'][:8]
            assert enc.ids[9:11] == template['input_ids'][9:11]
            if not new:
                assert original[a,b]['ids'] == enc.ids[:10]
            accepted.append(dict(group='new' if new else 'original',a=a,b=b,c=template['c'],
                                 a_id=enc.ids[8],b_id=enc.ids[9],c_id=enc.ids[10],
                                 wordnet_noun_offsets=' '.join(terms.get(f'{a}_{b}',[]))))
        else:
            assert new
            skipped.append(dict(a=a,b=b,reason=reason))
    assert len({(r['a_id'],r['b_id']) for r in accepted})==len(accepted)
    write_rows('pairs.csv',accepted)
    if skipped:
        write_rows('excluded.csv',skipped)
    return accepted, rows[0]['ids'][:8]


def evaluate(weights, pairs, prefix, device):
    state = torch.load(BASE/'probes.pt',map_location='cpu',weights_only=True)['en',FEATURE]
    model = Backbone(weights,device)
    for condition in ['baseline','layers1_16']:
        for start in range(0,len(pairs),32):
            batch = pairs[start:start+32]
            seq = [prefix+[r['a_id'],r['b_id']] for r in batch]
            f = model.read(seq,condition,start==0)[:,READS.index(FEATURE)]
            scores = torch.nn.functional.linear((f-state['mean'])/state['sd'],state['weight'],state['bias'])
            for r,i in zip(batch,scores.argmax(1).tolist()):
                r[condition]=state['labels'][i]
    with (BASE/'predictions.csv').open() as fp:
        previous={(r['a'],r['b'],r['mask']):r['predicted'] for r in csv.DictReader(fp)
                  if r['language']=='en' and r['read']==FEATURE and r['split']=='semantic'}
    for r in pairs:
        if r['group']=='original':
            for k in ['baseline','layers1_16']:
                assert r[k]==previous[r['a'],r['b'],k]
    write_rows('predictions.csv',pairs)
    with (BASE/'predictions.csv').open() as fp:
        controls = [r for r in csv.DictReader(fp) if r['language']=='en' and r['read']==FEATURE
                    and r['split']=='ordinary' and r['mask']=='baseline']
    counts = Counter(r['b'] for r in controls)
    assert len(controls)==200 and set(counts.values())=={8}
    correct_random = sum(r['b']==r['predicted'] for r in controls)
    lines = ['# Qwen3-8B 英文语义词组扩充','',
             '固定此前的 25 分类探针，在第 15 层的 b 位置读取注意力输出与正常 MLP 输出之和。遮挡范围为第 0–15 层，含两端。每个不同词组计一次。','',
             '| 词组范围 | 不同词组 | 不同目标词 | 未遮挡正确 | 遮挡后正确 |','|---|---:|---:|---:|---:|']
    for group,title in [('original','原组'),('new','新增'),('all','合并')]:
        subset=[r for r in pairs if group=='all' or r['group']==group]
        n=len(subset)
        cells=[]
        for k in ['baseline','layers1_16']:
            num=sum(r[k]==r['b'] for r in subset)
            cells.append(f'{100*num/n:.1f}% ({num}/{n})')
        lines.append(f'| {title} | {n} | {len(set(r["b"] for r in subset))} | '+ ' | '.join(cells)+' |')
    by_target=defaultdict(list)
    for r in pairs:
        by_target[r['b']].append(r['baseline']==r['b'])
    macro=sum(sum(v)/len(v) for v in by_target.values())/len(by_target)
    lines += ['',f'原有留出随机对照仍为 {correct_random}/{len(controls)}。合并语义组按 25 个目标词等权计，未遮挡准确率为 {100*macro:.1f}%。',
              '', '新增候选在运行模型前人工选定，要求是 Princeton WordNet 3.1 收录的双词名词表达。使用原实验的完整无逗号模板实际验证 a、b、c 各占一个 token。新词对与原探针的训练、验证及其他测试词对均不重叠。目标词沿用原 25 类，分类器及标准化参数固定。遮挡全部前 16 层时，同一 b 的不同搭配不能提供独立的遮挡恢复证据。',
              '', '[WordNet 3.1 词典数据](https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz)', '',
              '## 新增词组','', '| 第二个词 | 词组 |','|---|---|']
    for b in sorted(by_target):
        words = sorted(f"{r['a']} {b}" for r in pairs if r['b']==b and r['group']=='new')
        if words:
            lines.append(f'| {b} | '+', '.join(words)+' |')
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('wordnet',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    pairs,prefix=make_items(args.weights,args.wordnet)
    print(Counter(r['group'] for r in pairs),flush=True)
    if not args.prepare_only:
        evaluate(args.weights,pairs,prefix,'cuda:0')
