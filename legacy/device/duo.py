"""Two concurrent recovery processes. No simulator, service API or future exit times.
Test ready local prefixes, then issue the same two requests to one or two receivers.
Local IPC notification only. No external network or physical failure is inferred."""
from pathlib import Path
import sys,os,time,json,hashlib,random,argparse,multiprocessing as mp,traceback
os.environ.update(HF_HUB_OFFLINE='1',USE_TF='0',USE_FLAX='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
P=Path(__file__).resolve().parent
clock=time.perf_counter_ns
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as g:
        for b in iter(lambda:g.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def worker(c,card,root):
    try:
        vendor=root.parent.parent/'vendor'
        if vendor.exists():sys.path.insert(0,str(vendor))
        import torch,transformers
        import transformers.utils.import_utils as iu
        iu._torchvision_available=iu._librosa_available=False
        from transformers import DynamicCache,Qwen3ForCausalLM
        torch.set_num_threads(1);torch.set_grad_enabled(False);torch.cuda.set_device(card)
        dev=torch.device('cuda',card)
        name=torch.cuda.get_device_name(card)
        assert torch.__version__=='2.5.1+cu121' and transformers.__version__=='4.53.3'
        model=Qwen3ForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':str(dev)}).eval()
        sync=torch.cuda.synchronize
        def step(cache,x):
            return model(x.view(1,-1),past_key_values=cache,use_cache=True,logits_to_keep=1).logits[0,-1].argmax().reshape(1)
        def copy(cache,lim):
            w=DynamicCache()
            for i,(k,v)in enumerate(cache):w.update(k[:,:,:lim].contiguous().clone(),v[:,:,:lim].contiguous().clone(),i)
            return w
        def same(a,b):
            assert len(a)==len(b)==36
            return sum(all(torch.equal(x.view(torch.uint8),y.view(torch.uint8))for x,y in zip(i,j))for i,j in zip(a,b))
        def prepare(n,seed):
            torch.cuda.reset_peak_memory_stats()
            results=[]
            for i in range(2):
                ids=torch.randint(100,50000,(n,),generator=torch.Generator().manual_seed(seed+i)).to(dev)
                original=DynamicCache()
                for chunk in ids.split(1024):t=step(original,chunk)
                tokens=[]
                for _ in range(16):tokens.append(t);t=step(original,t)
                check=copy(original,n+16);ref=[int(t)]
                for _ in range(4):t=step(check,t);ref.append(int(t))
                del check
                results.append((original,tokens,ref))
            sync()
            return results
        def run(records,gaps,ids):
            result=[]
            for i in ids:
                cache=prefixes[i];ref,tok,gold=records[i]
                for it in tok[-gaps[i]:-1]:model.model(it.view(1,-1),past_key_values=cache,use_cache=True)
                t=step(cache,tok[-1]);sync()
                result.append((i,clock(),t))
            return result
        c.send(('ready',name,torch.__version__))
        while True:
            req=c.recv()
            if req[0]=='stop':break
            if req[0]=='input':
                n,seed=req[1:];records=prepare(n,seed)
                c.send(('input',[r[2]for r in records]))
            elif req[0]=='bind':
                ids,gaps=req[1:]
                prefixes={i:copy(records[i][0],n+16-gaps[i])for i in ids}
                sync();c.send('bound')
            elif req[0]=='go':
                received=clock()
                done=run(records,gaps,ids)
                c.send(('times',received,[(i,t)for i,t,_ in done]))
            elif req[0]=='check':
                tests=[]
                for i,t,out in done:
                    original,tokens,gold=records[i];cache=prefixes[i]
                    layers=same(cache,original);seq=[int(out)]
                    for _ in range(4):out=step(cache,out);seq.append(int(out))
                    tests.append(dict(sid=i,layers=layers,next=int(gold[0]==seq[0]),continuation=int(gold==seq)))
                c.send(('check',tests,torch.cuda.max_memory_allocated()))
                del prefixes,done
            elif req[0]=='drop':
                del records
                c.send('dropped')
    except BaseException:
        c.send(('error',traceback.format_exc()));raise
def recv(c):
    if not c.poll(270):raise TimeoutError('worker')
    a=c.recv()
    if a[0]=='error':raise RuntimeError(a[1])
    return a
def run(args):
    assert __debug__ and len(set(args.cards))==2
    cfg=json.loads((P/'duo.json').read_bytes())
    for k,h in cfg['weights'].items():assert sha(args.weights/k)==h
    dest=args.out;dest.mkdir(exist_ok=False,parents=True)
    sys0=mp.get_context('spawn')
    children=[];links=[]
    for card in args.cards:
        a,b=sys0.Pipe()
        proc=sys0.Process(target=worker,args=(b,card,args.weights))
        proc.start();children.append(proc);links.append(a)
    def both(cmd):
        for c in links:c.send(cmd)
        return [recv(c)for c in links]
    try:
        meta=[recv(c)for c in links];print(meta,flush=True)
        assert meta[0][1]==meta[1][1]
        total=0
        with (dest/'observations.jsonl').open('x')as wr:
            for ni,n in enumerate(cfg['lengths']):
                for rep in range(cfg['repetitions']):
                    seed=cfg['seed']+100*ni+2*rep
                    refs=both(('input',n,seed))
                    assert refs[0]==refs[1]
                    order=list(range(len(cfg['gaps'])));random.Random(seed).shuffle(order)
                    for ix in order:
                        gaps=cfg['gaps'][ix]
                        seq=(0,1)if rep%2==0 else (1,0)
                        for pos in range(2):
                            split=(pos+rep//2+ix+ni)%2
                            left=(ni+ix+rep)%2
                            who=[None,None]
                            who[left]=seq[:1]if split else seq
                            who[1-left]=seq[1:]if split else ()
                            for c,idx in zip(links,who):c.send(('bind',idx,gaps))
                            assert [recv(c)for c in links]==['bound','bound']
                            emitted=clock()
                            for j in [left,1-left]:links[j].send(('go',))
                            times=[recv(c)for c in links]
                            checks=both(('check',))
                            for (tag,rx,ts),(status,tests,peak)in zip(times,checks):
                                assert tag=='times' and status=='check' and len(tests)==len(ts)
                                for (sid,end),obs in zip(ts,tests):
                                    assert sid==obs['sid'] and emitted<=rx<end
                                    row=dict(**obs,seed=seed,n=n,rep=rep,ix=ix,gap=gaps[sid],split=split,position=pos,
                                             elapsed=(end-emitted)*1e-9,dispatch=(rx-emitted)*1e-9,peak=peak)
                                    wr.write(json.dumps(row)+'\n');wr.flush();total+=1
                                    assert obs['layers']==36 and obs['next'] and obs['continuation']
                    print('done',n,rep,total,flush=True)
                    assert both(('drop',))==['dropped']*2
        assert total==len(cfg['lengths'])*cfg['repetitions']*len(cfg['gaps'])*4
        (dest/'done.json').write_text(json.dumps(dict(devices=meta,rows=total,sha=sha(dest/'observations.jsonl'),code=sha(__file__),plan=sha(P/'duo.json'))))
    finally:
        for c in links:
            try:c.send(('stop',))
            except Exception:pass
        for pr in children:
            pr.join(12)
            if pr.is_alive():pr.terminate()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--weights',required=True,type=Path)
    a.add_argument('--cards',nargs=2,type=int,default=[0,1])
    a.add_argument('--out',type=Path,required=True)
    run(a.parse_args())
