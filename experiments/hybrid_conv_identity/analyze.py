from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
tables={};checked=0;audits=[];examples=[];two_donors=[]
for folder in ['results','followup']:
    base=root/folder;df=pd.read_csv(base/'summary.csv');v=json.loads((base/'protocol.json').read_text())['variants']
    assert json.loads((base/'complete.json').read_text())['seeds']==[101,102,103,104,105]
    for seed in range(101,106):
        z=np.load(base/f'items_{seed}.npz');audit=json.loads((base/f'audit_{seed}.json').read_text());audits.append(dict(run=folder,**audit))
        for name in ['max_noop_logit_error','max_b_state_error','max_untargeted_conv_error','max_untouched_qk_error']:assert audit[name]==0
        if folder=='followup':assert audit['max_b_state_error_all_layers']==0
        for pi,pair in enumerate([(0,1),(0,2),(2,1)]):
            for group in ['semantic','random_a']:
                k=f'{group}_{pi}';x=z[k+'_x'];pos=z[k+'_positions'];p=z[k+'_predictions'];d1=z[k+'_donor1'];d2=z[k+'_donor2'];ii=np.arange(len(x));b=x[ii,pos[:,0]];a=x[ii,pos[:,0]-1]
                assert len(x)==2560 and np.all(d1!=d2)
                assert not np.any(x==d1[:,None]) and not np.any(x==d2[:,None])
                assert np.all(x[ii,pos[:,1]]==x[ii,pos[:,0]+1])
                assert np.array_equal(p[0],p[v.index('noop')])
                for vi,variant in enumerate(v):
                    r=df[(df.seed==seed)&(df.group==group)&(df.pair==str(pair))&(df.variant==variant)].iloc[0]
                    donor=d2 if variant.startswith('swap2') else d1;rr=p[vi];ok=p[0]==b
                    values={'n':len(x),'correct':(rr==b).sum(),'first':(rr==a).sum(),'donor':(rr==donor).sum(),'baseline_correct':ok.sum(),
                     'correct_to_donor':(ok&(rr==donor)).sum(),'lost_correct':(ok&(rr!=b)).sum(),'gained_correct':(~ok&(rr==b)).sum()}
                    for key,val in values.items():assert r[key]==val,(folder,seed,k,variant,key)
                    checked+=len(x)
                if folder=='followup':
                    ori=np.load(root/'results'/f'items_{seed}.npz');ov=json.loads((root/'results/protocol.json').read_text())['variants']
                    for variant in set(v)&set(ov):assert np.array_equal(p[v.index(variant)],ori[k+'_predictions'][ov.index(variant)])
                if folder=='results' and group=='semantic':
                    follows=(p[v.index('swap_v_forward')]==d1)&(p[v.index('swap2_v_forward')]==d2)
                    two_donors.append(dict(seed=seed,pair=str(pair),n=len(x),both_donors=int(follows.sum())))
                    ix=np.flatnonzero(follows&(p[0]==b)&(p[v.index('zero_v_forward')]==a))
                    if seed==105 and pi==0:
                        j=int(ix[0]);end=int(np.flatnonzero(x[j]==332)[0])
                        examples.append(dict(seed=seed,pair=str(pair),index=j,memory=x[j,1:end].tolist(),query=int(x[j,pos[j,1]]),gold=int(b[j]),
                        baseline=int(p[0,j]),zero_v=int(p[v.index('zero_v_forward'),j]),donor1=int(d1[j]),swap1=int(p[v.index('swap_v_forward'),j]),donor2=int(d2[j]),swap2=int(p[v.index('swap2_v_forward'),j])))
            sx=z[f'semantic_{pi}_x'];rx=z[f'random_a_{pi}_x'];bp=z[f'semantic_{pi}_positions'][:,0]
            diff=sx!=rx;assert np.all(diff.sum(1)==1) and np.all(diff[np.arange(len(sx)),bp-1])
    tables[folder]=df

def aggregate(df):
    a=df.groupby(['group','variant'],sort=False)[['n','correct','first','donor','baseline_correct','correct_to_donor']].sum().reset_index()
    for col in ['correct','first','donor']:a[col+'_pct']=100*a[col]/a.n
    return a
allrows=aggregate(tables['results']);four=aggregate(tables['results'].query('seed!=104'));follow=aggregate(tables['followup'])
allrows.to_csv(root/'pooled_all.csv',index=False);four.to_csv(root/'pooled_four.csv',index=False);follow.to_csv(root/'pooled_followup.csv',index=False)
pd.DataFrame(two_donors).to_csv(root/'two_donor_consistency.csv',index=False)
def row(t,g,v):return t[(t.group==g)&(t.variant==v)].iloc[0]
lines=['# Hybrid 卷积是否提供额外的 b 身份信息：冻结 checkpoint 干预',
'', '这次测试为该解释提供了因果支持：第一层卷积把 b 的身份信息带到后续位置，后续计算确实会使用这部分信息选择答案。尚未验证同一次作答中另一个检索子空间是否已经形成语义融合，也没有测试 Kimi K3。',
'', '## 模型、输入与干预',
'', '使用原始 hybrid 的五个 seed 101–105，全部是第 1,200 轮、第 60,000 次更新的冻结权重，没有重新训练或挑选 checkpoint。每个 seed 使用三个原语义对子各 2,560 题，共 7,680 题；另生成逐题匹配的随机对照，只替换第一个成分 a，保持 b、查询、序列长度和其余位置不变。五个 seed 共 38,400 道语义题和 38,400 道随机题。',
'', '这个 toy hybrid 是核线性注意力与 softmax 注意力交替的四层模型，第 0、2 层含核宽 3 的因果深度卷积；它不是 Kimi K3 的实现。',
'', '令第一层卷积前的 V 投影为 u_t^V。卷积输出中，来源于位置 b、被送到位置 b+ℓ 的项为 w_(2−ℓ)^V ⊙ u_b^V，ℓ∈{1,2}。本次主要干预只删除这两项，或将其中的 u_b^V 替换为另一符号 d 的对应投影。输入中的 b 不变，其他来源项、卷积偏置及 Q/K 不变。其余层继续正常计算。',
'', 'b+1 是记忆序列中紧邻 b 的查询符号 Q；b+2 是其后的一个位置，可能是背景符号或 SEP。卷积信息随后仍需通过注意力、MLP 等后续计算影响答案，不能称作卷积直接输出答案。',
'', '## 五个 seed 的主要结果',
'', '| 条件 | 语义检索正确率 | 语义首 Token 错误 | 随机检索正确率 | 随机首 Token 错误 |',
'|---|---:|---:|---:|---:|']
for variant,label in [('baseline','原模型'),('zero_v_forward','删除向后传递的 b 的 V 信息'),('zero_qk_forward','只删除相应 Q/K 信息'),('swap_v_forward','把该 V 信息换成另一符号 d')]:
    s=row(allrows,'semantic',variant);r=row(allrows,'random_a',variant)
    lines.append(f'| {label} | {s.correct_pct:.2f}% | {s.first_pct:.2f}% | {r.correct_pct:.2f}% | {r.first_pct:.2f}% |')
lines+=['', 'V 信息删除对语义组和随机组都有很大影响，因此这是一条通用检索路径，不能将该影响本身解释成语义融合专属机制。语义组在失去该路径后更常转向 a。',
'', '## 身份替换证据', '', '| Seed | 原语义正确率 | 删除 V 后正确率 | 删除 V 后首 Token 错误 | 替换 V 后回答指定 d | 两个不同 d 都能改变为对应答案 |', '|---|---:|---:|---:|---:|---:|']
td=pd.DataFrame(two_donors).groupby('seed')[['n','both_donors']].sum()
for seed in range(101,106):
    t=aggregate(tables['results'].query('seed==@seed'));base=row(t,'semantic','baseline');cut=row(t,'semantic','zero_v_forward');swap=row(t,'semantic','swap_v_forward')
    lines.append(f'| {seed} | {base.correct_pct:.2f}% | {cut.correct_pct:.2f}% | {cut.first_pct:.2f}% | {swap.donor_pct:.2f}% | {100*td.loc[seed,"both_donors"]/td.loc[seed,"n"]:.2f}% |')
s=row(allrows,'semantic','swap_v_forward');r=row(allrows,'random_a','swap_v_forward')
lines += ['',f'替换符号 d 从未出现在该题输入中。换入 d 的卷积 V 信息后，语义题中 {int(s.donor):,}/{int(s.n):,}（{s.donor_pct:.2f}%）直接回答 d；随机题为 {r.donor_pct:.2f}%。原模型两组均未回答相应 d。另取第二个未出现的符号重复，得到相近的总体结果；上表最后一列要求同一道题对两次不同替换均回答对应符号。',
'', '这种方向明确的答案变化，比“删除组件后性能下降”更能说明该通道传递了被后续计算使用的身份信息。不过 seed 101、102 很少跟随替换身份，说明各 seed 的读取方式并不相同。',
'', '具体例子（seed 105）：记忆序列为 `(0,1,263)`，查询 `263`，正确答案 `1`。原模型回答 `1`；删除上述 V 项后回答 `0`；把这些项中的身份换成 `293` 后回答 `293`；换成 `104` 后回答 `104`。输入序列及 b 位置在所有层的隐藏状态完全不变。',
'', '额外的反向替换：把输入中的 b 改为 d 后，模型在语义原题上有 94.57% 回答新的正确前驱 d；仅把向后传递的卷积 V 信息恢复为原 b 后，有 46.72% 回答原 b。这进一步说明卷积消息可以影响答案身份，但不代表该通道对全部题目都是充分的。',
'', '## 两个卷积滞后项与来源对照', '', '| 语义组条件 | 正确率 | 首 Token 错误 |', '|---|---:|---:|']
for variant,label in [('baseline','原模型'),('zero_v_lag1','删除 b → b+1 的 V 项'),('zero_v_lag2','删除 b → b+2 的 V 项'),('zero_v_forward','同时删除两项'),('zero_a_v_future','删除 a → b+1 的 V 项')]:
    t=row(follow,'semantic',variant);lines.append(f'| {label} | {t.correct_pct:.2f}% | {t.first_pct:.2f}% |')
lines += ['', '单项影响与组合影响不是可加分解；来自 a 的对照和来自 b 的干预所用卷积系数、源向量及作用位置并非完全匹配，不能据此单独估计“语义”的因果效应。',
'', '## 异常 seed、精度与复核',
'', 'Seed 104 的第 1,200 轮在既有记录中处于终末损失峰值，算术准确率约为 3.60%；上面完整报告全部五个 seed，不把它替换成未保存的较早权重。额外排除该模型后的汇总如下：',
'', '| 四个其余 seed，语义组 | 正确率 | 首 Token 错误 |', '|---|---:|---:|']
for variant,label in [('baseline','原模型'),('zero_v_forward','删除向后传递的 b 的 V 信息'),('swap_v_forward','替换为另一符号 d 的 V 信息')]:
    t=row(four,'semantic',variant);lines.append(f'| {label} | {t.correct_pct:.2f}% | {t.first_pct:.2f}% |')
lines += ['', '- 所有模型权重运行前后逐项相同；无训练。空操作 logits 完全一致。',
'- 原输入条件下所有未来方向干预均保持 b 位置全部四层的隐藏状态逐项相同；V 干预保持卷积 Q/K 和所有未干预位置逐项相同。',
'- 使用直接重新计算卷积核验局部加减公式，最大浮点差约 1.91×10⁻⁶。',
'- 当前评估使用 float32、关闭 TF32、math SDPA。与历史 TF32 运行相比，38,400 个语义答案中有 4 个不同；所有比较均使用本次同一精度与同一输入的基线。',
'- 两次实验共有的条件逐题预测完全一致；本地根据保存的逐题文件重算全部计数并核对 CSV。',
'', '## 能够支持的结论',
'', '这些冻结 toy hybrid 确实使用了卷积提供的 b 身份信息；该信息能经后续位置形成有效检索路径，在 b 位置隐藏状态不变时影响最终答案。删去这条信息通路会显著降低正确率并增加首 Token 错误，替换其中的身份还能定向改变部分模型的答案。',
'', '尚未确认的部分：原有检索子空间是否已在同一样本中融合为一个语义单元；哪部分方向对应整体语义；这条路径是否解释 hybrid 与另一组 Transformer 训练结果的全部差异；Kimi K3 是否采用相同机制。因此原文继续保留 may / possible 是合适的。',
'', '本次结果作为独立机制实验保存，尚未写入论文。逐题文件在 results/、followup/；run.py 和 followup.py 为运行代码，analyze.py 为本地复核及本报告生成代码。']
(root/'REPORT_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(root/'verification.json').write_text(json.dumps({'verified_prediction_entries':checked,'all_count_checks_passed':True,'shared_run_predictions_identical':True,'example':examples,'audits':audits},ensure_ascii=False,indent=2),encoding='utf-8')
print('Verified prediction entries:',checked)
print(follow.query("group=='semantic'")[['variant','correct_pct','first_pct','donor_pct']].to_string(index=False))
