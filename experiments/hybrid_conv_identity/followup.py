"""Verify unchanged b states in every block and resolve the two forward taps."""
import argparse
import run as core
import torch

core.VARIANTS=['baseline','noop','zero_v_forward','zero_v_lag1','zero_v_lag2',
               'zero_a_v_future','swap_v_forward','swap2_v_forward','swap_a_v_future']
Base=core.Patch
class CheckedPatch(Base):
    def __init__(self,model):
        super().__init__(model);self.layer_states={}
        self.audit['max_b_state_error_all_layers']=0.
        for li,block in enumerate(model.blocks):
            def check(module,inputs,out,li=li):
                b=out[self.ii,self.bp]
                if self.mode=='baseline':self.layer_states[li]=b.clone()
                else:
                    err=(b-self.layer_states[li]).abs().max().item()
                    self.audit['max_b_state_error_all_layers']=max(self.audit['max_b_state_error_all_layers'],err)
                    assert err==0,(li,self.mode,err)
            self.handles.append(block.register_forward_hook(check))
    def conv(self,module,inputs,out):
        mode=self.mode
        if mode not in ['zero_a_v_future','swap_a_v_future']:return super().conv(module,inputs,out)
        # Source a contributes to b+1 via lag 2; b itself is deliberately untouched.
        src=inputs[0];w=self.m.embedding.embedding_dim;ch=slice(2*w,3*w)
        delta=-src[self.ii,ch,self.bp-1]
        if mode.startswith('swap'):
            block=self.m.blocks[0]
            donor=block.mixer.qkv(block.ln1(self.m.embedding(self.donor)))
            delta+=donor[:,ch]
        altered=out.clone();altered[self.ii,ch,self.bp+1]+=delta*module.weight[ch,0,0]
        if self.check:
            allow=torch.zeros_like(out,dtype=torch.bool);allow[self.ii,ch,self.bp+1]=True
            assert torch.equal(altered[~allow],out[~allow])
            changed=src.clone();changed[self.ii,ch,self.bp-1]+=delta
            ref=torch.nn.functional.conv1d(changed,module.weight,module.bias,module.stride,module.padding,module.dilation,module.groups)
            torch.testing.assert_close(altered[allow],ref[allow],rtol=2e-5,atol=3e-5)
        return altered

core.Patch=CheckedPatch
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[101,102,103,104,105]);ap.add_argument('--device',default='cuda');ap.add_argument('--batch',type=int,default=256);ap.add_argument('--limit',type=int,default=0)
    core.main(ap.parse_args())
