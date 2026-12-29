"""Generate English b translations preserving the original leading space and token ID."""
from pathlib import Path
import argparse, os, subprocess, json, hashlib, time
os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1')
from tokenizers import Tokenizer

parser=argparse.ArgumentParser()
parser.add_argument('weights',type=Path)
parser.add_argument('records',type=Path)
parser.add_argument('--prepare',action='store_true')
args=parser.parse_args()
W=args.weights
clock=time.monotonic()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readlines(p):
    return [json.loads(line) for line in p.read_text('utf8').splitlines() if line.strip()]
def dump(name,data):
    Path(name).write_text(json.dumps(data,indent=1,ensure_ascii=False),'utf8')
index=digest(W/'model.safetensors.index.json')
assert index=='f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc'
tok=Tokenizer.from_file(str(W/'tokenizer.json'))
def encode(s):return tok.encode(s,add_special_tokens=False).ids
pre='<|im_start|>user\n'
post='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
neutral={'en':'请把上面的英文单词译成自然的中文。只输出一个简短译文，不要解释。',
         'zh':'请把上面的汉字译成自然的英语。只输出一个简短译文，不要解释。'}
questions=readlines(args.records)
assert len(questions)==178 and len({q['id'] for q in questions})==178
terms={}
for q in questions:
    s,lang=q['phrase'],q['lang']
    assert encode(pre+q['prompt']+post)==q['input_ids'] and encode(s)==q['source_ids']
    assert q['prompt'].split('\n')[0]==s
    a,b=s.split() if lang=='en' else s
    if lang!='en':continue
    assert encode(' '+b)==q['source_ids'][1:]
    for w in (' '+b,):
        suffix=q['prompt'].split('\n',1)[1]
        assert terms.setdefault((lang,w),suffix)==suffix
assert len(terms)==71
todo=[]
for style in ('same','neutral'):
    for (lang,w),suffix in sorted(terms.items()):
        prompt=w+'\n'+(suffix if style=='same' else neutral[lang])
        ids=encode(pre+prompt+post)
        assert ids[len(encode(pre)):len(encode(pre))+len(encode(w))]==encode(w)
        todo.append(dict(style=style,lang=lang,word=w,prompt=prompt,input_ids=ids,source_ids=encode(w)))
print('Checked all prompts:',len(questions),'pairs',len(todo),'isolated prompts',flush=True)
if args.prepare:raise SystemExit
free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
state=[tuple(map(int,l.split(','))) for l in free.strip().splitlines()]
available=sorted(state,key=lambda x:(-x[1],x[2],x[0]))
assert available[0][1]>13500 and available[1][1]>7500
os.environ['CUDA_VISIBLE_DEVICES']=','.join(str(a[0]) for a in available[:2])
import torch,transformers,tokenizers
from transformers import AutoModelForCausalLM
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.manual_seed(573)
torch.backends.cuda.matmul.allow_tf32=False
torch.cuda.set_per_process_memory_fraction(.83,device=0)
torch.cuda.set_per_process_memory_fraction(.43,device=1)
dm={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1}
for i in range(36):dm['model.layers.%d'%i]=int(i>=24)
print('Loading',torch.__version__,transformers.__version__,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
model=AutoModelForCausalLM.from_pretrained(str(W),torch_dtype=torch.bfloat16,device_map=dm,
          attn_implementation='eager',local_files_only=True,use_safetensors=True).eval().requires_grad_(False)
assert model.config.num_attention_heads==32 and model.config.num_hidden_layers==36
assert all(p.dtype==torch.bfloat16 and p.is_cuda for p in model.parameters())
metadata=dict(model='Qwen3-8B',index=index,records_sha256=digest(args.records),script_sha256=digest(Path(__file__)),
    torch=str(torch.__version__),transformers=transformers.__version__,tokenizers=tokenizers.__version__,
    dtype='bf16',thinking=False,greedy=True,max_new=32,device_map=dm,attention='eager',intervention=None)
pad=151643
stops=[151645,151643]
@torch.inference_mode()
def batch(g):
    L=max(len(q['input_ids']) for q in g)
    ids=torch.full((len(g),L),pad,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,q in enumerate(g):
        seq=q['input_ids']
        ids[i,-len(seq):]=torch.tensor(seq)
        mask[i,-len(seq):]=1
    out=model.generate(input_ids=ids.cuda(),attention_mask=mask.cuda(),do_sample=False,use_cache=True,
        max_new_tokens=32,pad_token_id=pad,eos_token_id=stops,top_k=None,top_p=None,temperature=None)
    result=[]
    for q,seq in zip(g,out[:,L:].tolist()):
        end=next((i for i,v in enumerate(seq) if v in stops),len(seq))
        result.append(dict(**q,text=tok.decode(seq[:end],skip_special_tokens=False).strip(),
            ids=seq[:end],truncated=end==len(seq),batch=len(g)))
    return result
dest=Path('spaced.jsonl')
done=readlines(dest) if dest.exists() else []
if done:
    assert json.loads(Path('spaced_env.json').read_text('utf8'))==metadata
    assert all(all(r[k]==v for k,v in q.items()) for r,q in zip(done,todo))
dump('spaced_env.json',metadata)
todo=todo[len(done):]
with dest.open('a',encoding='utf8') as f:
    size=50
    while todo:
        group=todo[:size]
        try:result=batch(group)
        except torch.cuda.OutOfMemoryError:
            if size<4:raise
            size//=2
            torch.cuda.empty_cache()
            continue
        for r in result:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        f.flush()
        todo=todo[len(group):]
        print('remaining',len(todo),'elapsed',round(time.monotonic()-clock,1),'peak MB',
              [torch.cuda.max_memory_allocated(i)//2**20 for i in range(2)],flush=True)
print('FINISHED')
