"""Appendix F linear probe, applied to frequency-controlled domain models."""
import json, random, time, hashlib, pathlib, sys, os
import numpy as np
import torch
import torch.nn.functional as F
ROOT = pathlib.Path(os.environ.get("FREQUENCY_RUN_ROOT", pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0,str(ROOT))
import original_training as base
OUT = pathlib.Path(os.environ.get("FREQUENCY_PROBE_OUTPUT", pathlib.Path(__file__).resolve().parent))
OUT.mkdir(parents=True, exist_ok=True)
PAIRS = [(0,1),(0,2),(2,1),(9,10),(15,20)]
FORBIDDEN = set(PAIRS)
DATA_SEED = 20261219
DEVICE = torch.device('cuda' if os.environ.get('PROBE_DEVICE')=='cuda' else 'cpu')

def atomic(name,obj):
    base.atomic_json(OUT/name,obj)

def pack(memory,start):
    b=memory[start+1]; q=memory[start+2]
    row=[333,*memory,332,331,q,b,334]
    return row+[335]*(12-len(row)),start+2,b

def ordinary(rng,n,seen):
    rows=[];pos=[];labels=[]
    for b in range(331):
        for j in range(n):
            length=3+j%4
            while True:
                memory=rng.sample([v for v in range(331) if v!=b],length)
                start=rng.randrange(length-2)
                memory[start+1]=b
                if any(e in FORBIDDEN for e in zip(memory,memory[1:])):continue
                if (memory[start+2],b) in FORBIDDEN:continue
                prefix=tuple([333]+memory[:start+2])
                if prefix in seen:continue
                seen.add(prefix)
                row,p,y=pack(memory,start)
                rows.append(row);pos.append(p);labels.append(y)
                break
    return dict(rows=torch.tensor(rows),pos=torch.tensor(pos),labels=torch.tensor(labels))

def pair_tests(rng):
    groups={str(a)+','+str(b):dict(rows=[],pos=[],labels=[]) for a,b in PAIRS}
    used=set();pool=[v for v in range(331) if v not in {x for pair in PAIRS for x in pair}]
    for length,count in [(3,256),(4,768),(5,768),(6,768)]:
        for i in range(count):
            start=i%(length-2)
            while True:
                memory=rng.sample(pool,length)
                memory[start:start+2]=[-1,-2]
                signature=(tuple(memory),start)
                if signature not in used:used.add(signature);break
            for a,b in PAIRS:
                m=memory.copy();m[start:start+2]=[a,b]
                row,p,y=pack(m,start);d=groups[str(a)+','+str(b)]
                d['rows'].append(row);d['pos'].append(p);d['labels'].append(y)
    return {k:{kk:torch.tensor(vv) for kk,vv in v.items()} for k,v in groups.items()}

def get_data():
    rng=random.Random(DATA_SEED);seen=set()
    data={name:ordinary(rng,n,seen) for name,n in [('train',64),('validation',8),('ordinary_test',8)]}
    data['pairs']=pair_tests(rng)
    for name,n in [('train',64),('validation',8),('ordinary_test',8)]:
        d=data[name];assert torch.equal(torch.bincount(d['labels'],minlength=331),torch.full((331,),n))
        assert torch.equal(d['rows'][torch.arange(len(d['rows'])),d['pos']],d['labels'])
    prefixes=[]
    for name in ['train','validation','ordinary_test']:
        d=data[name];prefixes.append({tuple(r[:int(p)+1].tolist()) for r,p in zip(d['rows'],d['pos'])})
    assert all(not (prefixes[i]&prefixes[j]) for i in range(3) for j in range(i))
    torch.save(data,OUT/'probe_data.pt')
    atomic('data_audit.json',dict(seed=DATA_SEED,train=21184,validation=2648,ordinary_test=2648,
      all_331_classes_balanced=True,causal_prefixes_disjoint=True,pair_test_n=2560,
      pair_lengths={'3':256,'4':768,'5':768,'6':768},
      shared_contexts_and_positions_across_pairs=True,probe_excluded_pairs=PAIRS,
      ordinary_controls_not_held_out_from_transformer_training=True))
    return data

@torch.no_grad()
def block_hidden(model,rows,pos,mask=False,empty=False,check=False):
    emb=model.embedding(rows);block=model.blocks[0]
    if not mask and not empty:return block(emb),emb
    x=block.attention_norm(emb);attn=block.attention
    n,t,d=x.shape
    q,k,v=attn.qkv(x).reshape(n,t,3,8,32).unbind(2)
    q=attn.rope(q.transpose(1,2));k=attn.rope(k.transpose(1,2));v=v.transpose(1,2)
    allowed=torch.ones((n,1,t,t),device=x.device,dtype=torch.bool).tril()
    ix=torch.arange(n,device=x.device)
    if mask:allowed[ix,0,pos,pos-1]=False
    if check:
        scores=(q@k.transpose(-1,-2))/(32**.5)
        weights=scores.masked_fill(~allowed,float('-inf')).softmax(-1)
        if mask:assert weights[ix,:,pos,pos-1].abs().max().item()==0
        assert torch.allclose(weights.sum(-1),torch.ones_like(weights.sum(-1)),atol=1e-6)
    o=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,is_causal=False)
    o=attn.projection(o.transpose(1,2).reshape(n,t,d))
    h=emb+o;return h+block.mlp(block.mlp_norm(h)),emb

@torch.no_grad()
def extract(model,d,masked=False):
    features=[]
    for start in range(0,len(d['rows']),512):
        rows=d['rows'][start:start+512].to(DEVICE);p=d['pos'][start:start+512].to(DEVICE)
        h,e=block_hidden(model,rows,p,mask=masked)
        ix=torch.arange(len(rows),device=DEVICE)
        features.append((h[ix,p]-e[ix,p]).cpu())
    return torch.cat(features)

@torch.no_grad()
def checks(model,d):
    rows=d['rows'][:64].to(DEVICE);p=d['pos'][:64].to(DEVICE);ix=torch.arange(len(rows),device=DEVICE)
    h,e=block_hidden(model,rows,p);empty,_=block_hidden(model,rows,p,empty=True)
    empty_error=(h-empty).abs().max().item()
    assert empty_error<1e-4,empty_error
    changed=rows.clone()
    future=torch.arange(rows.shape[1],device=DEVICE)[None,:]>p[:,None]
    changed[future]=torch.randint(0,331,changed.shape,device=DEVICE)[future]
    hc,ec=block_hidden(model,changed,p)
    causal_error=((h-e)[ix,p]-(hc-ec)[ix,p]).abs().max().item()
    assert causal_error<1e-6,causal_error
    hm,_=block_hidden(model,rows,p,mask=True,check=True)
    hmc,_=block_hidden(model,changed,p,mask=True)
    assert (hm[ix,p]-hmc[ix,p]).abs().max().item()<1e-6
    # Full model output is not used by the probe.
    assert all(not x.requires_grad for x in model.parameters())
    return dict(empty_mask_max_abs_error=empty_error,future_tokens_max_abs_error=causal_error,
                masked_attention_exactly_zero=True,all_transformer_weights_frozen=True)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def run(seed,data):
    tick=time.monotonic();torch.manual_seed(seed)
    ck=ROOT/('seed'+str(seed))/'last.pt'
    checkpoint=torch.load(ck,map_location='cpu',weights_only=False)
    assert checkpoint['epoch']==1199 and checkpoint['optimizer_updates']==60000
    model=base.Model(339,256,8,4).to(DEVICE).eval()
    model.load_state_dict(checkpoint['model']);model.requires_grad_(False)
    del checkpoint
    integrity=checks(model,data['train'])
    z={name:extract(model,data[name]).to(DEVICE) for name in ['train','validation','ordinary_test']}
    y={name:data[name]['labels'].to(DEVICE) for name in z}
    mu=z['train'].mean(0);std=z['train'].std(0,unbiased=False).clamp_min(1e-6)
    z={k:(v-mu)/std for k,v in z.items()}
    probe=torch.nn.Linear(256,331).to(DEVICE)
    torch.nn.init.zeros_(probe.weight);torch.nn.init.zeros_(probe.bias)
    opt=torch.optim.AdamW([{'params':[probe.weight],'weight_decay':.01},
                          {'params':[probe.bias],'weight_decay':0.}],lr=.01,betas=(.9,.999),eps=1e-8)
    best=-1;best_epoch=None;best_state=None;history=[]
    generator=torch.Generator().manual_seed(DATA_SEED+seed)
    for epoch in range(1,101):
        order=torch.randperm(len(z['train']),generator=generator).to(DEVICE)
        total_loss=0.
        for idx in order.split(2048):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(probe(z['train'][idx]),y['train'][idx])
            loss.backward();opt.step();total_loss+=loss.item()*len(idx)
        if epoch==1 or epoch%5==0:
            with torch.no_grad():correct=int((probe(z['validation']).argmax(-1)==y['validation']).sum())
            history.append(dict(epoch=epoch,validation_correct=correct,validation_n=2648,train_loss=total_loss/21184))
            if correct>best:
                best=correct;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in probe.state_dict().items()}
            print(json.dumps(dict(seed=seed,probe_epoch=epoch,validation_accuracy=correct/2648)),flush=True)
    probe.load_state_dict(best_state);probe.eval()
    predictions={}
    with torch.no_grad():
        ordinary_pred=probe(z['ordinary_test']).argmax(-1).cpu()
        ordinary_correct=int((ordinary_pred==data['ordinary_test']['labels']).sum())
        for key,d in data['pairs'].items():
            predictions[key]={}
            for mode,masked in [('baseline',False),('masked',True)]:
                f=extract(model,d,masked).to(DEVICE)
                pred=probe((f-mu)/std).argmax(-1).cpu()
                predictions[key][mode]=pred
    results={}
    for key,preds in predictions.items():
        a,b=map(int,key.split(','));n=len(preds['baseline'])
        results[key]={mode:dict(correct=int((p==b).sum()),first=int((p==a).sum()),n=n,
                         accuracy=float((p==b).float().mean())) for mode,p in preds.items()}
        results[key]['paired_changes']=dict(wrong_to_correct=int(((preds['baseline']!=b)&(preds['masked']==b)).sum()),
                                          correct_to_wrong=int(((preds['baseline']==b)&(preds['masked']!=b)).sum()))
    result=dict(seed=seed,checkpoint=str(ck),checkpoint_sha256=sha(ck),checkpoint_epoch=1199,
      selected_probe_epoch=best_epoch,validation_accuracy=best/2648,
      ordinary=dict(correct=ordinary_correct,n=2648,accuracy=ordinary_correct/2648),
      pairs=results,checks=integrity,elapsed_seconds=time.monotonic()-tick)
    torch.save(dict(state_dict={k:v.cpu() for k,v in best_state.items()},mean=mu.cpu(),std=std.cpu(),
      selected_epoch=best_epoch,predictions=predictions,ordinary_predictions=ordinary_pred),OUT/('probe_seed'+str(seed)+'.pt'))
    atomic('history_seed'+str(seed)+'.json',history);atomic('result_seed'+str(seed)+'.json',result)
    print('RESULT '+json.dumps(result),flush=True)
    del model,probe,z
    if DEVICE.type=='cuda':torch.cuda.empty_cache()
    return result

def main():
    torch.set_num_threads(4)
    if DEVICE.type=='cuda':
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.20)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    atomic('protocol.json',dict(source='D:/paper_icml2027.pdf, Appendix F pp17-18',
      representation='first complete block output at displayed b minus input embedding e_b',
      frozen_model=True,output_classes=331,feature_dimension=256,precision='float32',
      standardization='train only; population std floored at 1e-6',train_n=21184,val_n=2648,test_n=2648,
      lr=.01,weight_decay_weights=.01,weight_decay_bias=0.,batch_size=2048,epochs=100,
      initialization='zero weights and bias',selection='earliest best ordinary validation accuracy, epoch1 and multiples5',
      mask='first block all heads b<-a before softmax; same probe and scaler, no refitting',
      caveats=['Current checkpoints use domain-controlled arithmetic, unlike paper Appendix E models.',
               '(9,10) and (15,20) excluded from probe training but NOT held out from Transformer training.',
               'Original paper probe examples unavailable: regenerated samples match specified counts and constraints.',
               'Paper does not specify numerical precision, data RNG, optimizer betas or std convention; FP32, RNG20261219, AdamW defaults and population std used.'],
      device=str(DEVICE),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES')))
    data=get_data();results=[]
    for seed in [101,102,103]:results.append(run(seed,data))
    aggregate={'ordinary':sum(r['ordinary']['accuracy'] for r in results)/3}
    for mode in ['baseline','masked']:
        aggregate[mode]={key:sum(r['pairs'][key][mode]['accuracy'] for r in results)/3 for key in data['pairs']}
        aggregate[mode]['target_pair_mean']=sum(aggregate[mode][key] for key in ['0,1','0,2','2,1'])/3
    atomic('summary.json',dict(results=results,aggregate=aggregate))
    atomic('complete.json',dict(completed=time.strftime('%Y-%m-%d %H:%M:%S'),seeds=[101,102,103]))
    print('ALL_COMPLETE '+json.dumps(aggregate),flush=True)
if __name__=='__main__':main()
