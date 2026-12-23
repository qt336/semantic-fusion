"""Check the two archives and the published 194-pair retrieval comparisons."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
TABLES=HERE.parents[1]/'results'/'paper_tables'

def digest(data):
    return sha256(data).hexdigest()

def checked(name):
    with ZipFile(HERE/name) as z:
        assert z.testzip() is None
        inventory={p:h for h,p in (l.split('  ',1) for l in z.read('SHA256SUMS.txt').decode().splitlines())}
        assert set(inventory)==set(z.namelist())-{'SHA256SUMS.txt'}
        rows={p:z.read(p) for p in inventory}
        for p,raw in rows.items():
            assert digest(raw)==inventory[p],p
        return rows

def read_lines(buf):
    return list(map(json.loads,buf.splitlines()))

def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))[1:]

def run():
    mask=checked('Qwen3-8B_early16_results.zip')
    comma=checked('Qwen3-8B_paired_results.zip')
    for p in ('run/answers.jsonl','run/items.jsonl','run/runtime.json','run/adjudications.json','run/audit.json'):
        assert mask[p]==comma[p],p
    for tag,archive,files in (
        ('mask',mask,{'items.csv':'early16/items.csv','pairs.csv':'early16/pairs.csv','summary.csv':'early16/summary.csv','review.csv':'early16/review.csv','statistics.json':'early16/statistics.json','report.html':'early16/Qwen3-8B_early16_report.html'}),
        ('comma',comma,{'items.csv':'paired_items.csv','pairs.csv':'pairs.csv','queries.csv':'queries.csv','probe_groups.csv':'probe_groups.csv','review.csv':'review.csv','statistics.json':'statistics.json','report.html':'Qwen3-8B_paired_report.html'})):
        for file,source in files.items():
            assert (HERE/(tag+'_'+file)).read_bytes()==archive[source]
    audit=json.loads(mask['run/early16_meta.json'])
    assert audit['unmasked_match'] and audit['sanity_n']==48 and audit['layers']==list(range(16)) and audit['heads']==32
    assert digest(mask['run/items.jsonl'])==audit['input_sha256']
    assert digest(mask['run/answers.jsonl'])==audit['original_answers_sha256']
    items={(v['sample_id'],v['condition']):v for v in read_lines(mask['run/items.jsonl'])}
    assert len(items)==7760
    raw=read_lines(mask['run/answers.jsonl'])+read_lines(mask['run/early16_answers.jsonl'])
    scores={}; outputs={}
    fixes=json.loads(mask['run/adjudications.json'])
    fixes.update({sid+'|early16':v for sid,v in json.loads(mask['run/early16_adjudications.json']).items()})
    fixed=set()
    for r in raw:
        k,c=r['sample_id'],r['condition']
        assert c in ('plain','comma','early16') and (k,c) not in scores and not r['truncated']
        item=items[k,'comma' if c=='comma' else 'plain']
        assert all(item[p]==r[p] for p in ('pair_id','language','a','b','c','display'))
        if c=='early16':
            assert r['target_max']==0 and r['checked_weights']==512
        a,b,q=r['a'],r['b'],r['c']
        txt=r['answer_raw']
        outputs[k,c]=txt
        key=k+'|'+c
        if key in fixes:
            fixed.add(key)
            assert fixes[key]['raw']==txt and ('字是“'+fixes[key]['answer']+'”') in txt
            ans=fixes[key]['answer']
        elif r['language']=='en':
            ans=txt.split()[0].lower()
        else:
            ans=txt.strip('“”')[:1]
        scores[k,c]={a:'A',b:'B',q:'Q'}.get(ans,'Other')
    assert fixed==set(fixes) and len(raw)==len(scores)==11640
    by_lang=defaultdict(list)
    groups=defaultdict(set)
    for (sid,cond),r in items.items():
        if cond!='plain':continue
        by_lang[r['language']].append(sid)
        groups[r['pair_id']].add(r['c'])
        pos=r['display_start']
        assert r['input_ids'][pos:pos+3]==r['constituent_ids']
        alt=items[sid,'comma']['input_ids'][:]
        assert alt[pos+1]==alt[pos+3]==11
        del alt[pos+3];del alt[pos+1]
        assert alt==r['input_ids']
    assert len(groups)==194 and all(len(q)==20 for q in groups.values())
    for tag,condition,fields in [('mask','early16',(7,8,11,12)),('comma','comma',(8,9,12,13))]:
        data=csvrows(HERE/(tag+'_items.csv'))
        assert len(data)==len({x[0] for x in data})==3880
        for row in data:
            k=row[0]
            assert [row[j] for j in fields]==[outputs[k,'plain'],outputs[k,condition],scores[k,'plain'],scores[k,condition]]
    results=json.loads((HERE/'mask_statistics.json').read_bytes())
    alt=json.loads((HERE/'comma_statistics.json').read_bytes())
    tab16=(TABLES/'table_16_qwen-intervention.tex').read_text(encoding='utf8')
    tab17=(TABLES/'table_17_qwen-prompts.tex').read_text(encoding='utf8')
    idx=json.loads((TABLES/'index.json').read_bytes())
    for record in idx:
        if record['number'] in (16,17):
            assert digest((HERE.parents[1]/record['path']).read_bytes())==record['sha256']
    by_lang['all']=by_lang['en']+by_lang['zh']
    for lang,ids in by_lang.items():
        n=len(ids)
        assert n=={'en':1760,'zh':2120,'all':3880}[lang]
        counts=[Counter(scores[k,t] for k in ids) for t in ('plain','early16','comma')]
        p,m,c=counts
        s=results[lang]
        assert [p['B'],m['B'],c['B']]==[s['correct_plain'],s['correct_early16'],alt[lang]['comma'][0]]
        assert [p['A'],m['A']]==[s['before']['A'],s['after']['A']]
        if lang!='all':
            assert ' & '.join([f'{n:,}']+[f'{v*100/n:.2f}' for v in (p['B'],m['B'],p['A'],m['A'])]) in tab16
        for test,u,d in [('early16',s['wrong_to_right'],s['right_to_wrong']),('comma',alt[lang]['improved'],alt[lang]['worse'])]:
            assert sum(scores[k,'plain']!='B' and scores[k,test]=='B' for k in ids)==u
            assert sum(scores[k,'plain']=='B' and scores[k,test]!='B' for k in ids)==d
        assert sum(scores[k,'plain']=='A' and scores[k,'early16']=='B' for k in ids)==s['wrong_a_to_correct']
        print(lang,n,'correct plain / mask / comma',p['B'],m['B'],c['B'])
    for seq,before,after in [('cash cow lake','cash','cow'),('棋子湖','棋','子')]:
        k,=[key for (key,c),r in items.items() if c=='plain' and r['display']==seq]
        assert items[k,'plain']['prompt'] in tab17
        assert (outputs[k,'plain'],outputs[k,'early16'])==(before,after)
    print('PASS: 194 pairs, 3,880 matched questions, 11,640 outputs, Tables 16 and 17.')

if __name__=='__main__':
    run()
