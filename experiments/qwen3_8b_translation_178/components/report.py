"""Produce a standalone reader for all 178 paired and isolated translation prompts."""
from measure import *
from html import escape as esc

def records(file):
    with (here/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

pairs=load('records.jsonl')
iso={(x['style'],x['lang'],x['word']):x for x in load('isolated.jsonl')+load('spaced.jsonl')}
rows=records('paired.csv')
idx={(r['id'],r['style']):r for r in rows}
names={'same':'原提示','neutral':'单词提示','same_id':'原提示，保留英文空格','neutral_id':'单词提示，保留英文空格'}
label={'none':'未匹配','a':'等于 a','b':'等于 b','both':'同时等于 a 和 b','ab':'拼接 a + b','ba':'拼接 b + a'}
summary=records('summary.csv')
headline=[r for r in summary if r['metric']=='single' and r['language']=='all']
def cell(name,r):
    return f'<td>{r[name]} / 178 <small>{r[name+"_pct"]}%</small></td>'
def meas(x):
    return (f'<tr><td>{names[x["style"]]}</td><td>'+('完全相同' if x['matching']=='exact' else '规范化')+'</td>'+
            ''.join(cell(c,x) for c in ('base','block','control'))+'</tr>')
def render(x):
    phrase=x['phrase'];lang=x['lang'];k=x['id'];r=idx[k,'same']
    kind=r['exact_block']
    new=kind in single and r['exact_base'] not in single
    robust=all(idx[k,m]['exact_block'] in single for m in names)
    flags=' '.join([lang,kind,'new' if new else '', 'hit' if kind in single else '',
                    'robust' if robust else '', 'changed' if r['block']!=r['base'] else '',
                    'normalized' if r['normalized_block'] in single else ''])
    tag=label[kind]
    s=[f'<details data-flags="{flags}" data-word="{esc(phrase.lower())} {k}">',
       '<summary><div class="cols">'+''.join(f'<span>{esc(t)}</span>' for t in
       (phrase,r['a_alone'],r['b_alone'],r['base'],r['block'],tag))+'</div></summary>',
       f'<article><p>{k}　·　各列为模型原文。单独译文保留异常输出。</p>',
       '<h3>词对原始 Prompt</h3><pre>'+esc(x['prompt'])+'</pre>',
       '<div class="trip">'+''.join('<div><b>'+title+'</b><pre>'+esc(x[c]['text'])+'</pre></div>'
       for c,title in zip(conds,['未遮挡','遮挡 b 对 a','换行对照']))+'</div>']
    for st in ('same','neutral'):
        left=iso[st,lang,r['a']]
        right=iso[st,lang,r['b']]
        s.append('<h3>'+names[st]+'下单独翻译两成分</h3><div class="duo">')
        for v,status in [(left,'a'),(right,'b')]:
            s.append('<div><b>'+status+' 的 Prompt</b><pre>'+esc(v['prompt'])+'</pre><b>回答</b><pre>'+esc(v['text'])+'</pre></div>')
        s.append('</div>')
        if lang=='en':
            rb=iso[st,lang,' '+r['b']]
            s.append('<p>保留前导空格的 b</p><pre>'+esc(rb['prompt'])+'</pre><b>回答</b><pre>'+esc(rb['text'])+'</pre>')
        modes=[st,st+'_id'] if lang=='en' else [st]
        for m in modes:
            z=idx[k,m]
            s.append('<p>'+names[m]+'　·　遮挡后精确比较为「'+label[z['exact_block']]+'」，规范化后为「'+label[z['normalized_block']]+'」。</p>')
    s.append('</article></details>')
    return ''.join(s)
page="""<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-8B · 词对翻译与单成分译文</title><style>
body{background:#f5f6fa;color:#1e3549;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1120px;margin:auto;padding:32px 4vw 84px}header,small,p{color:#556a7e}header{font-weight:bold;letter-spacing:1px}
h1{font-size:clamp(23px,3.1vw,34px);line-height:1.35}h2{font-size:21px;margin-top:28px}h3{font-size:16px}
.chart,details{background:white;border:1px solid #dae1ea;border-radius:10px;overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{text-align:left;padding:8px 14px;border-bottom:1px solid #e8edf2}
th,.labels{background:#e6eef5;color:#24435e}td:nth-child(4),.cols span:nth-child(5){color:#a13e22;font-weight:bold}
td small{margin-left:4px}tbody tr:first-child{background:#eaf6f2}
details{margin:6px 0}details[open]{border-color:#719895}summary{cursor:pointer;list-style:none}summary:hover{background:#f0f7f8}
.cols{display:grid;grid-template-columns:1fr 1fr 1fr 1.25fr 1.25fr .9fr;gap:10px;padding:11px 14px}
.cols span{overflow-wrap:anywhere}.cols span:first-child{font-weight:bold}.cols span:last-child{color:#0c655b}
.labels{position:sticky;top:0;font-size:14px;border-radius:7px}
article{border-top:1px solid #dbe5ec;padding:0 15px;background:#fbfdff}
.trip,.duo{display:grid;gap:16px;grid-template-columns:repeat(3,minmax(0,1fr))}.duo{grid-template-columns:repeat(2,minmax(0,1fr))}
pre{background:#eef3f7;padding:10px;white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 "Microsoft YaHei",sans-serif}
input,select{max-width:100%;font:inherit;padding:6px;border:1px solid #c2ced8;border-radius:6px;background:white;color:inherit}
.tools{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:14px}
@media(max-width:710px){.duo,.trip{grid-template-columns:1fr}.cols{grid-template-columns:1fr 1fr;gap:4px}.labels{display:none}
.cols span:before{display:block;color:#587189;font-size:12px;font-weight:400}.cols span:nth-child(1):before{content:"词对"}.cols span:nth-child(2):before{content:"单独翻译 a"}
.cols span:nth-child(3):before{content:"单独翻译 b"}.cols span:nth-child(4):before{content:"未遮挡"}.cols span:nth-child(5):before{content:"遮挡后"}.cols span:nth-child(6):before{content:"精确比较"}}</style>
<main><header>QWEN3-8B　/　178 个词对　/　275 个不同成分</header><h1>遮挡后，整条回答是否等于单独翻译某个成分的回答？</h1>
<p>逐题比较整条文本，沿用原题中的翻译要求。43 题遮挡后与单个成分精确匹配，其中 35 题匹配 b、8 题匹配 a。相比基线新增 42 题，另有 1 题失去匹配。拼接两成分才得到的回答单独统计。</p>
<div class="chart"><table><thead><tr><th>单独翻译的设置</th><th>比较规则</th><th>未遮挡</th><th>遮挡 b 对 a</th><th>换行对照</th></tr></thead><tbody>"""
page+=''.join(meas(r) for r in sorted(headline,key=lambda x:(x['matching']!='exact',list(names).index(x['style']))))
page+="""</tbody></table></div><p>单词提示取消惯用义要求。保留英文空格的检查让第二个词的 Token ID 与原词对一致，中文沿用已有输出。规范化统一字符宽度与大小写、合并空白、去掉两端标点。匹配不评价翻译正误，单独翻译也可能出错。</p>
<h2>逐题复核</h2><p>默认展示原提示下的精确匹配。点击任意一行可查看完整提示、换行对照和其他问法的输出。切换筛选只改变所选题目，列表各列仍显示原提示结果。</p>
<div class="tools"><select id="which" aria-label="匹配条件"><option value="hit">遮挡后匹配单个成分</option><option value="">全部 178 题</option>
<option value="new">遮挡后新增匹配</option><option value="b">只匹配 b</option><option value="a">只匹配 a</option><option value="robust">四种设置都匹配单个成分</option>
<option value="normalized">规范化后匹配单个成分</option><option value="none">任何精确模式均未匹配</option></select>
<input id="q" type="search" placeholder="搜索词对或编号" aria-label="搜索词对或编号"><span id="n"></span></div>
<div class="cols labels"><span>词对</span><span>单独翻译 a</span><span>单独翻译 b</span><span>未遮挡</span><span>遮挡后</span><span>精确比较</span></div>"""
first=['big cheese','brain trust','背书','卡壳','背锅','耳目','眼红','blue blood','blind alley','软肋']
page+=''.join(render(x) for x in sorted(pairs,key=lambda x:first.index(x['phrase']) if x['phrase'] in first else len(first)))
page+="""</main><script>
const get=id=>document.getElementById(id);
function refresh(){
 const q=get('q').value.trim().toLowerCase(),flag=get('which').value;
 let n=0;
 for(const d of document.querySelectorAll('details')){
   d.hidden=!(d.dataset.word.includes(q)&&(!flag||d.dataset.flags.split(' ').includes(flag)));
   if(!d.hidden)n++;
 }
 get('n').textContent=n+' 题';
}
get('q').oninput=refresh;get('which').onchange=refresh;refresh();
</script></html>"""
(here/'report.html').write_text(page,encoding='utf-8')
