"""Fixed tile Qwen3 BF16 forward, torch 2.5.1+cu121 Windows A40. New execution contract."""
from pathlib import Path
import os,sys,time,json,math,gzip,hashlib
P=Path(__file__).resolve().parent;D=P.parent;W=Path(os.environ['DS_MODEL'])
sys.path.insert(0,str(D/'work/vendor'))
os.environ.update(OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1')
import torch
from safetensors import safe_open
torch.set_num_threads(1);torch.set_grad_enabled(False)
def rms(x,w):
    z=x.float()
    return (z*torch.rsqrt((z*z).mean(-1,keepdim=True)+1e-6)).bfloat16()*w
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
def mat(x,w,b):
    if (len(x)==128 and w.shape[0]==6144) or (len(x)==256 and w.shape[0]==4096):
        return (torch.nn.functional.pad(x,(0,0,0,128))@w.T)[:len(x)]
    return x@w.T
def old_mat(x,w,b):
    return torch.bmm(x.view(-1,b,x.shape[-1]),w.T.expand(len(x)//b,-1,-1)).reshape(len(x),-1)
def sync():torch.cuda.synchronize()
def equal(a,b,n):
    return [int(i) for i in range(36) if not torch.equal(a[i,:,:n].view(torch.uint8),b[i,:,:n].view(torch.uint8))]
class Model:
    def __init__(self,card):
        torch.cuda.set_device(card)
        self.dev=torch.device('cuda',card)
        assert torch.cuda.mem_get_info(self.dev)[0]>21.5e9
        torch.cuda.set_per_process_memory_fraction(21.5e9 / torch.cuda.get_device_properties(self.dev).total_memory,self.dev)
        paths=sorted(W.glob('model-*.safetensors'))
        assert len(paths)==5
        weights={}
        for f in paths:
            with safe_open(str(f),framework='pt',device='cpu')as z:
                for name in z.keys():weights[name]=z.get_tensor(name).to(self.dev)
        self.emb=weights.pop('model.embed_tokens.weight')
        self.final=weights.pop('model.norm.weight')
        self.head=weights.pop('lm_head.weight');self.layers=[]
        for l in range(36):
            def w(s):return weights.pop('model.layers.'+str(l)+'.'+s+'.weight')
            self.layers.append([w('input_layernorm'),torch.cat([w('self_attn.'+a+'_proj')for a in 'qkv']),w('self_attn.q_norm'),w('self_attn.k_norm'),w('self_attn.o_proj'),w('post_attention_layernorm'),torch.cat([w('mlp.'+a+'_proj')for a in ('gate','up')]),w('mlp.down_proj')])
        assert not weights and self.emb.dtype==torch.bfloat16
        n=12288
        inv=1./(1000000.**(torch.arange(0,128,2,dtype=torch.float32,device=self.dev)/128))
        freq=torch.arange(n,device=self.dev).float().view(-1,1)*inv[None,:]
        f=torch.cat([freq,freq],-1)[:,None,:]
        self.cos,self.sin=f.cos().bfloat16(),f.sin().bfloat16()
        sync();print('ready',card,torch.cuda.memory_allocated()/1e9,flush=True)
    def empty(self,n=12288):return torch.empty((36,2,n,8,128),device=self.dev,dtype=torch.bfloat16)
    def forward(self,ids,kv,at,end,logits=True):
        # Only sealed blocks precede 'at'. The final partial block is rebuilt with masked padding.
        assert 0<=at<end<=12000 and at%128==0
        hi=(end+127)//128*128;sz=hi-at
        indices=ids[at:end]
        if hi>end:indices=torch.nn.functional.pad(indices,(0,hi-end))
        x=self.emb.index_select(0,indices)
        c=self.cos[at:hi];s=self.sin[at:hi]
        def rotate(q):
            u,v=q.chunk(2,-1)
            return q*c+torch.cat([-v,u],-1)*s
        for i,(ln,qkv,qn,kn,out,post,gate,down) in enumerate(self.layers):
            q,k,v=mat(rms(x,ln),qkv,64).view(sz,48,128).split([32,8,8],dim=1)
            q=rotate(rms(q,qn));k=rotate(rms(k,kn))
            kv[i,0,at:hi].copy_(k);kv[i,1,at:hi].copy_(v)
            keys,vals=kv[i,:,:hi].repeat_interleave(4,dim=2).unbind()
            y=torch.ops.aten._efficient_attention_forward(q[None],keys[None],vals[None],None,None,None,None,None,0.,2,False)[0]
            x=x+mat(y.reshape(sz,4096),out,128)
            u,v=mat(rms(x,post),gate,64).chunk(2,-1)
            x=x+mat(torch.nn.functional.silu(u)*v,down,128)
        if logits:return torch.mv(self.head,rms(x[end-at-1],self.final))
    def run(self,ids,kv,at,end,block):
        for t in range(at,end,block):
            z=self.forward(ids,kv,t,min(t+block,end),t+block>=end)
        return z
def smoke():
    m=Model(int(sys.argv[1]));a=m.empty();b=m.empty()
    x=torch.randint(20,50000,(12288,),generator=torch.Generator().manual_seed(43191)).to(m.dev)
    for n in [128,256,512,1024,2048,4096,8192,12000]:
        st=time.perf_counter();z=m.forward(x,a,0,n);sync()
        print('cold',n,round(time.perf_counter()-st,4),int(z.argmax()),flush=True)
    for n in [255,513,1024,1539,2048,4097,8192,12000]:
        z=m.run(x,a,0,n,2048)
        y=m.run(x,b,0,n,128 if n<=2048 else 1024)
        print('compare',n,equal(a,b,n),torch.equal(z,y),int(z.argmax()),int(y.argmax()),flush=True)
        pos=n-33
        m.run(x,b,0,pos,1024)
        for cut in [pos,pos+1,n]:
            y=m.run(x,b,pos//128*128,cut,128)
            print('live',cut,equal(a,b,cut),flush=True)
    print('peak',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':smoke()
