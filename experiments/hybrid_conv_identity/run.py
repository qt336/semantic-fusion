"""Source-specific convolution interventions in frozen, archived toy hybrids.

Patch only first-block convolution contributions from b to b+1/b+2.
V-only patches preserve Q/K, the input tokens, and the first-block state at b.
"""
import argparse,csv,hashlib,io,json,time,zipfile,sys
from pathlib import Path
import numpy as np
import torch

VARIANTS=['baseline','noop','zero_v_forward','zero_qk_forward','zero_all_forward',
          'swap_v_forward','swap_qk_forward','swap_all_forward','swap_v_lag1',
          'swap_v_lag2','swap2_v_forward','full_b_swap','restore_v_forward']
PAIRS=[(0,1),(0,2),(2,1)]
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def csvsave(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Patch:
    def __init__(self,model):
        self.m=model;self.mode='baseline';self.cache=None;self.bstate=None
        self.audit={'max_noop_logit_error':0.,'max_b_state_error':0.,'max_untargeted_conv_error':0.,'max_untouched_qk_error':0.,'max_patch_formula_error':0.}
        self.handles=[model.blocks[0].mixer.conv.register_forward_hook(self.conv),model.blocks[0].register_forward_hook(self.block)]
    def block(self,module,inputs,out):
        state=out[self.ii,self.bp]
        if self.mode=='baseline':self.bstate=state.clone()
        elif self.mode not in ['full_b_swap','restore_v_forward']:
            err=(state-self.bstate).abs().max().item()
            self.audit['max_b_state_error']=max(self.audit['max_b_state_error'],err)
            assert err==0
    def conv(self,module,inputs,out):
        mode=self.mode;src=inputs[0];width=self.m.embedding.embedding_dim
        assert module.groups==3*width and module.kernel_size==(3,) and module.padding==(2,)
        if mode=='baseline':self.cache=out.detach().clone();return out
        if mode=='full_b_swap':return out
        if mode=='noop':delta=src[self.ii,:,self.bp]-src[self.ii,:,self.bp]
        elif mode.startswith('zero'):delta=-src[self.ii,:,self.bp]
        else:
            target=self.orig if mode=='restore_v_forward' else (self.donor2 if mode.startswith('swap2') else self.donor)
            block=self.m.blocks[0]
            donor=block.mixer.qkv(block.ln1(self.m.embedding(target)))
            delta=donor-src[self.ii,:,self.bp]
        ch=slice(2*width,3*width) if '_v_' in mode else (slice(0,2*width) if '_qk_' in mode else slice(None))
        lags=[1] if mode.endswith('lag1') else ([2] if mode.endswith('lag2') else [1,2])
        altered=out.clone()
        for lag in lags:
            # Causal depthwise Conv1d: output t uses source t-lag with weight[2-lag].
            altered[self.ii,ch,self.bp+lag]+=delta[:,ch]*module.weight[ch,0,2-lag]
        if self.check:
            allow=torch.zeros_like(out,dtype=torch.bool)
            for lag in lags:allow[self.ii,ch,self.bp+lag]=True
            err=(altered[~allow]-out[~allow]).abs().max().item()
            self.audit['max_untargeted_conv_error']=max(self.audit['max_untargeted_conv_error'],err);assert err==0
            if '_v_' in mode:
                err=(altered[:,:2*width]-out[:,:2*width]).abs().max().item()
                self.audit['max_untouched_qk_error']=max(self.audit['max_untouched_qk_error'],err);assert err==0
            # Check the patch against a direct convolution after replacing only the source channels.
            changed=src.clone();changed[self.ii,ch,self.bp]+=delta[:,ch]
            ref=torch.nn.functional.conv1d(changed,module.weight,module.bias,module.stride,module.padding,module.dilation,module.groups)
            err=(altered[allow]-ref[allow]).abs().max().item()
            self.audit['max_patch_formula_error']=max(self.audit['max_patch_formula_error'],err)
            torch.testing.assert_close(altered[allow],ref[allow],rtol=2e-5,atol=3e-5)
        return altered

def inputs(archive,seed,limit):
    ds=np.load(archive/'joint'/f'joint_{seed}.npz');rng=np.random.default_rng(41800+seed)
    out=[]
    for pi,(a,b) in enumerate(PAIRS):
        key=f'semantic_{pi}';x=ds[key+'_x'].astype(np.int64);pos=ds[key+'_positions'].astype(np.int64)
        if limit:x=x[:limit];pos=pos[:limit]
        control=x.copy();d1=[];d2=[]
        for i,row in enumerate(x):
            pool=np.setdiff1d(np.arange(3,331),row)
            aa,u,v=rng.choice(pool,3,replace=False);control[i,pos[i,0]-1]=aa;d1.append(u);d2.append(v)
        out.append((pi,'semantic',x,pos,np.array(d1),np.array(d2),ds[key+'_baseline_answer'][:len(x)]))
        out.append((pi,'random_a',control,pos,np.array(d1),np.array(d2),None))
    return out

@torch.no_grad()
def main(args):
    begin=time.time();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    archive=Path(args.archive);sys.path.insert(0,str(archive));from model import ToyModel
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    dump(out/'protocol.json',{'variants':VARIANTS,'seeds':args.seeds,'epoch':1200,'pair_list':PAIRS,'random_seed':'41800+model_seed',
         'scope':'block 0 source-b convolution contributions only; forward taps at b+1 and b+2; all other computations rerun normally',
         'precision':'float32, TF32 disabled, math SDPA','batch_size':args.batch,'seed104':'known terminal loss spike; report all seeds and additionally 101,102,103,105',
         'no_training':True,'torch':str(torch.__version__),'model_source_sha256':sha(archive/'model.py'),'script_sha256':sha(__file__)})
    rows=[]
    with zipfile.ZipFile(archive/'hybrid_models_epoch1200.zip') as z:
        for seed in args.seeds:
            start=time.time();raw=z.read(f'hybrid_seed{seed}/epoch1200.pt');state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert state['epoch']==1200 and state['step']==60000
            m=ToyModel('hybrid').eval().requires_grad_(False).to(args.device);m.load_state_dict(state['model'],strict=True)
            patch=Patch(m);saved={};audit={'seed':seed,'weights_sha256':hashlib.sha256(raw).hexdigest(),'archived_prediction_differences':0,'archived_n':0}
            for pi,group,x,pos,d1,d2,archpred in inputs(archive,seed,args.limit):
                n=len(x);pred=np.empty((len(VARIANTS),n),dtype=np.int16);p_orig=np.zeros((len(VARIANTS),n),np.float32);p_donor=p_orig.copy()
                for offset in range(0,n,args.batch):
                    sl=slice(offset,offset+args.batch);xx=torch.as_tensor(x[sl],device=args.device);bp=torch.as_tensor(pos[sl,0],device=args.device);qp=torch.as_tensor(pos[sl,1],device=args.device)
                    ii=torch.arange(len(xx),device=args.device);patch.ii=ii;patch.bp=bp;patch.orig=xx[ii,bp];patch.donor=torch.as_tensor(d1[sl],device=args.device);patch.donor2=torch.as_tensor(d2[sl],device=args.device);patch.check=offset==0
                    assert torch.all(bp+2<xx.shape[1]) and torch.all(bp<qp)
                    for vi,variant in enumerate(VARIANTS):
                        patch.mode=variant;inp=xx
                        if variant in ['full_b_swap','restore_v_forward']:
                            inp=xx.clone();inp[ii,bp]=patch.donor
                        logits=m(inp)[ii,qp]
                        if variant=='baseline':base=logits.clone()
                        if variant=='noop':
                            error=(logits-base).abs().max().item();patch.audit['max_noop_logit_error']=max(patch.audit['max_noop_logit_error'],error);assert error==0
                        probs=logits.softmax(-1);pred[vi,sl]=logits.argmax(-1).cpu().numpy()
                        p_orig[vi,sl]=probs[ii,patch.orig].cpu().numpy();p_donor[vi,sl]=probs[ii,patch.donor].cpu().numpy()
                key=f'{group}_{pi}';saved.update({key+'_x':x,key+'_positions':pos,key+'_donor1':d1,key+'_donor2':d2,key+'_predictions':pred,key+'_p_b':p_orig,key+'_p_donor1':p_donor})
                if archpred is not None:audit['archived_prediction_differences']+=int((archpred!=pred[0]).sum());audit['archived_n']+=n
                b=x[np.arange(n),pos[:,0]];a=x[np.arange(n),pos[:,0]-1];baseok=pred[0]==b
                for vi,variant in enumerate(VARIANTS):
                    rr=pred[vi];donor=d2 if variant.startswith('swap2') else d1
                    rows.append(dict(seed=seed,pair=str(PAIRS[pi]),group=group,variant=variant,n=n,correct=int((rr==b).sum()),first=int((rr==a).sum()),donor=int((rr==donor).sum()),
                      baseline_correct=int(baseok.sum()),correct_to_donor=int((baseok&(rr==donor)).sum()),lost_correct=int((baseok&(rr!=b)).sum()),gained_correct=int((~baseok&(rr==b)).sum()),
                      p_b=float(p_orig[vi].mean()),p_donor1=float(p_donor[vi].mean())))
                print(seed,key,'baseline',round(float(baseok.mean()),4),'V-swap donor',round(float((pred[VARIANTS.index('swap_v_forward')]==d1).mean()),4),flush=True)
            for h in patch.handles:h.remove()
            for name,t in m.state_dict().items():assert torch.equal(t.cpu(),state['model'][name])
            audit.update(patch.audit);audit['elapsed_seconds']=time.time()-start
            np.savez_compressed(out/f'items_{seed}.npz',**saved);dump(out/f'audit_{seed}.json',audit);csvsave(out/'summary.csv',rows)
            del m,patch;torch.cuda.empty_cache()
            print('SEED_DONE',seed,round(audit['elapsed_seconds'],1),flush=True)
    dump(out/'complete.json',{'elapsed_seconds':time.time()-begin,'seeds':args.seeds,'rows':len(rows)})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[101,102,103,104,105]);ap.add_argument('--device',default='cuda');ap.add_argument('--batch',type=int,default=256);ap.add_argument('--limit',type=int,default=0)
    main(ap.parse_args())
