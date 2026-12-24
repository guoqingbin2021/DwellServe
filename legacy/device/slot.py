"""One logical standby allocation on a real GPU, controlled disconnect on a local socket.
Synthetic tokens and known history. Cold replay uses the same chunks and generated tokens.
The slot quota applies to standbys, not model weights or the independent reference."""
from pathlib import Path
import os,time,sys,json,argparse,hashlib,socket,random
P=Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE='1',USE_TF='0',USE_FLAX='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,str(P.parent/'analysis'))
from controller import retire
clock=time.perf_counter_ns
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def protocol():
    return dict(lengths=[1024,4096,8192],seed=2701181,gaps=[4,8,14],old_missing=14,positions=16,repeats=3,code=sha(Path(__file__)),weights=sha(P/'duo.json'),rule='Single reserved slot. Initialize foreign KV. Pair Retire and Keep with alternating order, test fixed BF16 SDPA. Report setup, loopback socket EOF, time to next token, continuity over five tokens and byte equality of 36 KV layers. No remote network. Use all records.')
def test(args):
    spec=protocol()
    assert spec==json.loads((P/'protocol.json').read_bytes())
    vendor=args.weights.parent.parent/'vendor'
    if vendor.exists():sys.path.insert(0,str(vendor))
    import torch,transformers
    import transformers.utils.import_utils as iu
    iu._torchvision_available=iu._librosa_available=False
    from transformers import DynamicCache,Qwen3ForCausalLM
    assert torch.__version__=='2.5.1+cu121' and transformers.__version__=='4.53.3'
    torch.cuda.set_device(args.gpu);torch.set_grad_enabled(False);torch.set_num_threads(1)
    dev=torch.device('cuda',args.gpu)
    for n,h in json.loads((P/'duo.json').read_bytes())['weights'].items():assert sha(args.weights/n)==h
    name=torch.cuda.get_device_name(dev)
    assert torch.cuda.mem_get_info(dev)[0]>30e9
    model=Qwen3ForCausalLM.from_pretrained(args.weights,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':str(dev)}).eval()
    sync=torch.cuda.synchronize
    def step(kv,ids):
        return model(ids.reshape(1,-1),past_key_values=kv,use_cache=True,logits_to_keep=1).logits[0,-1].argmax().reshape(1)
    def prefill(x):
        c=DynamicCache()
        for block in x.split(1024):z=step(c,block)
        return c,z
    def view(cache,k):
        obj=DynamicCache()
        for l,(u,v)in enumerate(cache):obj.update(u[:,:,:k,:],v[:,:,:k,:],l)
        return obj
    def write(dst,c,k):
        assert len(dst)==len(c)==36
        for layer,source in zip(dst,c):
            for a,b in zip(layer,source):a[:,:,:k,:].copy_(b[:,:,:k,:])
    def check(c,ref):
        return sum(all(torch.equal(a.view(torch.uint8),b.view(torch.uint8))for a,b in zip(l,r))for l,r in zip(c,ref))
    def continuation(c,y):
        ids=[y.item()]
        for k in range(4):y=step(c,y);ids.append(y.item())
        return ids
    def measure(n,gap,seed,methods):
        gen=torch.Generator().manual_seed(seed)
        old,x=torch.randint(100,50000,(2,n),generator=gen).to(dev)
        c,v=prefill(x);tokens=[]
        for _ in range(16):tokens.append(v);v=step(c,v)
        size=n+16
        gold=continuation(view(c,size),v)
        slot=[(torch.empty_like(a),torch.empty_like(b))for a,b in c]
        addresses=[a.data_ptr()for z in slot for a in z]
        prior,_=prefill(old)
        for order,arm in enumerate(methods):
            write(slot,prior,n);sync()
            assert check(view(slot,n),prior)==36
            x0,x1=socket.socketpair()
            try:
                sync();ts=clock()
                protected=arm=='retire' and retire(spec['old_missing'])
                if protected:
                    done=size-gap
                    assert not retire(16-gap)
                    warm,_=prefill(x)
                    for tok in tokens[:16-gap]:step(warm,tok)
                    write(slot,warm,done);sync();del warm
                else:done=0
                sync();prep=clock()-ts
                t0=clock();x0.close()
                assert x1.recv(1)==b''
                received=clock()
                if done:dest=view(slot,done)
                else:dest,_=prefill(x)
                for tok in tokens[max(0,done-n):]:pred=step(dest,tok)
                sync();t1=clock()
                assert addresses==[a.data_ptr()for z in slot for a in z]
                layers=check(dest,c);seq=continuation(dest,pred)
                yield dict(gpu=name,n=n,seed=seed,gap=gap,arm=arm,order=order,prepared=done,setup_ms=prep/1.e6,notice_ms=(received-t0)/1.e6,
                           elapsed_ms=(t1-t0)/1.e6,layers=layers,next_token=seq[0]==gold[0],continuation=seq==gold,active_slot_count=1)
                del dest
            finally:x0.close();x1.close()
    with args.out.open('x',encoding='utf8')as fp:
        for i,n in enumerate(spec['lengths']):
            for r in range(spec['repeats']):
                for k,g in enumerate(spec['gaps']):
                    methods=['keep','retire']
                    if (i+k+r)%2:methods.reverse()
                    for row in measure(n,g,spec['seed']+i*100+r*10+k,methods):
                        fp.write(json.dumps(row,sort_keys=True)+'\n');fp.flush()
                        print(n,g,row['arm'],round(row['elapsed_ms'],2),row['layers'],row['continuation'],flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--gpu',type=int,default=1);ap.add_argument('--lock',action='store_true')
    arg=ap.parse_args()
    if arg.lock:
        with (P/'protocol.json').open('x')as f:json.dump(protocol(),f,sort_keys=True)
    else:test(arg)
