"""Pair stored translations with independent, isolated prompts. No correctness labels."""
import collections, csv, hashlib, json, math, re, unicodedata
from pathlib import Path

here=Path(__file__).resolve().parent
def locate(name):
    path=here/name
    if name=='records.jsonl' and not path.exists():
        return here.parent/name
    return path
def load(name):
    return [json.loads(s) for s in locate(name).read_text(encoding='utf-8').splitlines() if s]
def write(name,rows):
    with (here/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(name):return hashlib.sha256(locate(name).read_bytes()).hexdigest()
def clean(s):
    t=unicodedata.normalize('NFKC',s).casefold().strip()
    while t and (t[-1].isspace() or unicodedata.category(t[-1]).startswith('P')):t=t[:-1]
    while t and (t[0].isspace() or unicodedata.category(t[0]).startswith('P')):t=t[1:]
    return re.sub(r'\s+',' ',t)


def split(row):
    a,b=row['phrase'].split() if row['lang']=='en' else row['phrase']
    return a,b


def match(s,a,b,lang,normalize):
    if normalize:
        s,a,b=map(clean,(s,a,b))
    if not s:return 'none'
    if s==a==b:return 'both'
    if s==a:return 'a'
    if s==b:return 'b'
    sep=' ' if lang=='zh' else ''
    if a and b:
        if s==a+sep+b:return 'ab'
        if s==b+sep+a:return 'ba'
    return 'none'


def sign_p(n1,n2):
    n=n1+n2
    return min(1.0,2*sum(math.comb(n,j) for j in range(min(n1,n2)+1))/(2**n))


styles=('same','neutral')
conds=('base','block','control')
single={'a','b','both'}
categories={'single':single,'a_only':{'a'},'b_only':{'b'},'ambiguous':{'both'},
            'concatenated':{'ab','ba'},'either_pattern':single|{'ab','ba'}}
def report():
    runtime=json.loads((here/'runtime.json').read_text('utf8'))
    assert runtime['records_sha256']==sha('records.jsonl')
    assert runtime['script_sha256']==sha('components.py')
    assert runtime['greedy'] and not runtime['thinking'] and runtime['max_new']==32
    pairs=load('records.jsonl')
    assert len(pairs)==len(set(r['id'] for r in pairs))==178
    assert collections.Counter(r['lang'] for r in pairs)=={'zh':106,'en':72}
    raw=load('isolated.jsonl')
    lookup={(r['style'],r['lang'],r['word']):r for r in raw}
    expect={(style,r['lang'],w) for r in pairs for w in split(r) for style in styles}
    assert len(lookup)==len(raw)==550 and set(lookup)==expect
    assert all(r['verified_zero_per_condition']==512 for r in pairs)
    assert all(not p[c]['truncated'] for c in conds for p in pairs)
    print('isolated',len(raw),'empty',sum(not x['text'] for x in raw),
          'truncated',sum(x['truncated'] for x in raw))
    distinct=[]
    for lang,w in sorted({(r['lang'],r['word']) for r in raw}):
        row=dict(lang=lang,word=w)
        for style in styles:
            r=lookup[style,lang,w]
            row[style+'_prompt']=r['prompt'];row[style+'_text']=r['text']
            row[style+'_truncated']=int(r['truncated'])
        distinct.append(row)
    write('isolated.csv',distinct)
    spaced_env=json.loads((here/'spaced_env.json').read_text('utf8'))
    assert spaced_env['script_sha256']==sha('spaced.py')
    for key in ['records_sha256','model','index','torch','transformers','greedy','thinking','max_new']:
        assert spaced_env[key]==runtime[key]
    spaced=load('spaced.jsonl')
    lead={(r['style'],r['word']):r for r in spaced}
    assert len(spaced)==len(lead)==142
    assert all(r['lang']=='en' and r['word'].startswith(' ') and r['text'] and not r['truncated'] for r in spaced)
    details=[]
    scores=[]
    stats=[]
    for mode in (*styles, 'same_id', 'neutral_id'):
        style=mode.split('_')[0]
        subset=[]
        for r in pairs:
            lang=r['lang']; a,b=split(r)
            ra=lookup[style,lang,a];rb=lookup[style,lang,b]
            if mode.endswith('_id') and lang=='en':
                rb=lead[style,' '+b]
                assert rb['prompt']==' '+lookup[style,lang,b]['prompt']
            if mode.endswith('_id'):
                assert ra['source_ids']==r['source_ids'][:1] and rb['source_ids']==r['source_ids'][1:]
            if style=='same':
                for v in (ra,rb):assert v['prompt'].split('\n',1)[1]==r['prompt'].split('\n',1)[1]
            x=dict(id=r['id'],style=mode,lang=lang,phrase=r['phrase'],a=a,b=b,
                   a_alone=ra['text'],b_alone=rb['text'],base=r['base']['text'],
                   block=r['block']['text'],control=r['control']['text'],
                   a_same_id=int(ra['source_ids']==r['source_ids'][:1]),
                   b_same_id=int(rb['source_ids']==r['source_ids'][1:]),
                   isolated_truncated=int(ra['truncated'] or rb['truncated']))
            for m in ('exact','normalized'):
                for c in conds:
                    x[m+'_'+c]=match(x[c],x['a_alone'],x['b_alone'],lang,m=='normalized')
            subset.append(x)
            details.append(x)
        for m in ('exact','normalized'):
            norm=clean if m=='normalized' else lambda s:s
            for lang in ('all','en','zh'):
                ss=[x for x in subset if lang=='all' or x['lang']==lang]
                n=len(ss)
                for key,labels in categories.items():
                    hit={c:{r['id'] for r in ss if r[m+'_'+c] in labels} for c in conds}
                    d=dict(style=mode,matching=m,language=lang,metric=key,n=n)
                    for c in conds:
                        d[c]=len(hit[c]);d[c+'_pct']=round(100*len(hit[c])/n,2)
                    for c in ('base','control'):
                        new,loss=len(hit['block']-hit[c]),len(hit[c]-hit['block'])
                        d['gain_vs_'+c]=new;d['loss_vs_'+c]=loss
                        d['diff_vs_'+c+'_pp']=round(100*(new-loss)/n,2)
                        d['p_vs_'+c]=float(f'{sign_p(new,loss):.7g}')
                    scores.append(d)
                s=dict(style=mode,matching=m,language=lang,n=n)
                for c in conds:
                    unrelated=[]
                    for r in ss:
                        others=[v for v in subset if v['lang']==r['lang'] and not
                                {v['a'],v['b']}.intersection({r['a'],r['b']})]
                        pred=norm(r[c])
                        cnt=sum(bool(pred) and pred in (norm(v['a_alone']),norm(v['b_alone'])) for v in others)
                        unrelated.append(cnt/len(others))
                    s[c+'_matched_pct']=round(100*sum(r[m+'_'+c] in single for r in ss)/n,3)
                    s[c+'_unrelated_pct']=round(100*sum(unrelated)/n,3)
                stats.append(s)
    write('paired.csv',details);write('summary.csv',scores);write('unrelated.csv',stats)

    matches=[]
    for x in details:
        if x['style']!='same' or x['exact_block'] not in single:
            continue
        v={k:x[k] for k in ('id','lang','phrase','a_alone','b_alone','base','block','control','exact_block')}
        v['new_vs_base']=int(x['exact_base'] not in single)
        matches.append(v)
    write('matches.csv',matches)
    for x in scores:
        if x['metric']=='single' or x['language']=='all' and x['style']=='same':
            print(*(x[k] for k in ['style','matching','language','metric','n','base','block','control',
                      'gain_vs_base','loss_vs_base','p_vs_base']))
    return details,scores,stats


if __name__=='__main__':
    report()
