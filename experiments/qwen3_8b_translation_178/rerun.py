"""Replay the 178 recorded direct prompts on a local Qwen3-8B checkpoint.
Adapted from the original run to omit the separate nine-example experiment.
Usage: python rerun.py /path/to/Qwen3-8B new_answers.jsonl
"""
import os,json,sys,hashlib,subprocess
from pathlib import Path
os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
from tokenizers import Tokenizer

if not __debug__ or len(sys.argv) != 3:
    raise SystemExit("Use python rerun.py /path/to/Qwen3-8B new_answers.jsonl with assertions enabled")
output=Path(sys.argv[2])
if output.exists(): raise FileExistsError(output)
W=Path(sys.argv[1])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
index=sha(W/'model.safetensors.index.json')
assert index=='f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc'
tok=Tokenizer.from_file(str(W/'tokenizer.json'))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
pre='<|im_start|>user\n'
post='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

prompts=[]
with Path(__file__).with_name('records.jsonl').open(encoding='utf8') as f:
    for line in f:
        rec=json.loads(line)
        ids=enc(pre+rec['prompt']+post)
        a,b=rec['a_pos'],rec['b_pos']
        assert ids==rec['input_ids'] and b==a+1 and a>0
        assert ids[a-1]==enc('\n')[0]
        assert ids[a:b+1]==rec['source_ids']==enc(rec['phrase'])
        prompts.append(dict(task='direct',id=rec['id'],ids=ids,a=a,b=b))
assert len(prompts)==178 and len(set(r['id'] for r in prompts))==178
mem=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
free=dict(tuple(map(int,l.split(','))) for l in mem.strip().splitlines())
gpu=sorted(free,key=free.get,reverse=True)[:5]
if min(free[g] for g in gpu)<5050:raise RuntimeError(str(free))
os.environ['CUDA_VISIBLE_DEVICES']=','.join(map(str,gpu))
import torch,transformers
from transformers import AutoModelForCausalLM
from contextlib import contextmanager
torch.set_num_threads(2);torch.set_grad_enabled(False);torch.manual_seed(573)
torch.backends.cuda.matmul.allow_tf32=False
for d in range(5): torch.cuda.set_per_process_memory_fraction(0.246,device=d)
dm={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':4,'lm_head':4}
for i in range(36):dm['model.layers.%d'%i]=sum(i>=t for t in [5,14,23,31])
print('Loading',torch.__version__,transformers.__version__,gpu,free,flush=True)
model=AutoModelForCausalLM.from_pretrained(str(W),torch_dtype=torch.bfloat16,device_map=dm,
          attn_implementation='eager',local_files_only=True,use_safetensors=True).eval().requires_grad_(False)
assert all(p.dtype==torch.bfloat16 and p.is_cuda for p in model.parameters())
assert model.config.num_attention_heads==32 and model.config.num_hidden_layers==36
pad=151643;stops=[151645,151643]
conds=['base','block','control']
cap=32
@contextmanager
def hooks(pos,L):
    seen={};handles=[]
    def edit(layer,args,kw):
        if kw['hidden_states'].shape[1]==1:return
        m=kw['attention_mask']
        assert m.shape==(3*len(pos),1,L,L)
        b=torch.tensor(pos,device=m.device)
        j=torch.arange(len(pos),device=m.device)*3
        orig=torch.stack([m[j+1,0,b,b-1],m[j+2,0,b,b-2]])
        local=m.clone()
        local[j+1,0,b,b-1]=-torch.inf
        local[j+2,0,b,b-2]=-torch.inf
        seen[layer.layer_idx]=[j,b,orig]
        return args,dict(kw,attention_mask=local)
    def check(layer,args,output):
        p=output[1]
        if p.shape[2]==1:return
        j,b,orig=seen[layer.layer_idx]
        assert p.shape==(3*len(pos),32,L,L)
        seen[layer.layer_idx]=(orig,torch.stack([p[j+1,:,b,b-1],p[j+2,:,b,b-2],p[j,:,b,b-1],p[j,:,b,b-2]]))
    try:
        for i in range(16):
            att=model.model.layers[i].self_attn
            handles.extend([att.register_forward_pre_hook(edit,with_kwargs=True),att.register_forward_hook(check)])
        yield
        assert len(seen)==16
        assert torch.stack([v[0].cpu() for v in seen.values()]).count_nonzero()==0
        probs=torch.stack([v[1].cpu() for v in seen.values()])
        assert torch.isfinite(probs).all() and probs[:,:2].count_nonzero()==0
        assert (probs[:,2:].amax(-1)>0).all()
    finally:
        for h in handles:h.remove()
@torch.inference_mode()
def batch(group):
    n=len(group);L=max(len(r['ids']) for r in group)
    ids=torch.full((n,L),pad,dtype=torch.long);mask=torch.zeros_like(ids);pos=[]
    for i,r in enumerate(group):
        k=len(r['ids']);ids[i,-k:]=torch.tensor(r['ids']);mask[i,-k:]=1;pos.append(L-k+r['b'])
    ids=ids.repeat_interleave(3,0).cuda();mask=mask.repeat_interleave(3,0).cuda()
    with hooks(pos,L):
        pred=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,use_cache=True,max_new_tokens=cap,
                pad_token_id=pad,eos_token_id=stops,top_k=None,top_p=None,temperature=None)
    outs=pred[:,L:].tolist()
    answers=[]
    for i,r in enumerate(group):
        row=dict(id=r['id'],task=r['task'],verified_zero_per_condition=512,batch=len(group)*3)
        for j,cond in enumerate(conds):
            seq=outs[i*3+j];idx=next((l for l,v in enumerate(seq) if v in stops),len(seq))
            row[cond]=dict(text=tok.decode(seq[:idx],skip_special_tokens=False).strip(),ids=seq[:idx],truncated=idx==len(seq))
        answers.append(row)
    return answers

with output.open('x',encoding='utf8') as f:
    for i in range(0,len(prompts),20):
        result=batch(prompts[i:i+20])
        for r in result:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
        f.flush()
        print(i+len(result),'of',len(prompts),flush=True)
