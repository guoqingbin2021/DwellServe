"""Qwen3-8B A40 paired local instrumentation. Independent caches and CUDA streams."""
from pathlib import Path
import time,json,os,sys,random,hashlib,threading,platform
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/"runs"/"device"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(card):
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT/"prototype"))
    from gpu import Device,torch,DynamicCache
    import transformers
    torch.cuda.set_device(card)
    assert torch.cuda.mem_get_info(card)[0]>32e9 and "A40" in torch.cuda.get_device_name(card)
    cfg=dict(card=card,name=torch.cuda.get_device_name(card),torch=torch.__version__,transformers=transformers.__version__,
      python=platform.python_version(),driver="torch.cuda",precision="bf16",backend="sdpa",model="Qwen3-8B",
      setup="prebuilt independent DynamicCaches. Decoding thread self-feeds until the measured stream completes. Warm-up excluded. Wall time includes Python and launch; CUDA stream interval includes idle gaps. No vLLM, no network.",
      repeats=4,order=[[0,1],[1,0],[1,0],[0,1]],prefix=[0,4096,8192],length=[256,1024,2048],batch=1,other_ctx=4096,
      sources={str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__).resolve(),ROOT/'prototype/gpu.py',ROOT/"work/trace/agent.npy",ROOT/"work/weights/Qwen3-8B/config.json",ROOT/"work/weights/Qwen3-8B/model.safetensors.index.json")})
    out=OUT/str(card)
    out.mkdir(exist_ok=True,parents=True)
    plan=out/'plan.json'
    if not plan.exists():plan.write_text(json.dumps(cfg),encoding='utf8')
    assert json.loads(plan.read_bytes())==cfg
    print('locked',sha(plan),flush=True)
    d=Device("8B",card)
    assert len(d.pool)>135000
    other=1
    fore=torch.cuda.Stream(device=card)
    back=torch.cuda.Stream(device=card)
    _,other_token=d.build(other,0,cfg["other_ctx"],offset=15000)
    def forward(cache,ids):
        return d.net(ids,past_key_values=cache,use_cache=True,logits_to_keep=1).logits[0,-1].argmax().view(1,1)
    def generation(ready,stop):
        with torch.inference_mode(),torch.cuda.device(card),torch.cuda.stream(back):
            c=d.caches[other]
            token=d.pool.new_tensor([[other_token]])
            start=time.perf_counter()
            intervals=[]
            while not stop.is_set() and len(intervals)<100:
                t=time.perf_counter()
                if intervals:ready.set()
                token=forward(c,token)
                back.synchronize()
                intervals.append((t,time.perf_counter()))
            assert len(intervals)>=2 and c.get_seq_length()==cfg['other_ctx']+len(intervals)
            return intervals
    def pair(p,n,on,off):
        if p:
            c=d.caches[0]
            c.crop(p)
        else:c=DynamicCache()
        assert c.get_seq_length()==p
        d.caches[other].crop(cfg["other_ctx"])
        torch.cuda.synchronize()
        ready,stop=threading.Event(),threading.Event()
        if on:
            f=pool.submit(generation,ready,stop)
            if not ready.wait(15):
                stop.set()
                f.result()
                raise RuntimeError("no background progress")
        try:
            with torch.inference_mode(),torch.cuda.stream(fore):
                a,b,e=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start=time.perf_counter()
                a.record()
                for i in range(0,n,1024):
                    j=off+p+i
                    tok=forward(c,d.pool[j:j+min(1024,n-i)].view(1,-1))
                b.record()
                fore.synchronize()
                tt=time.perf_counter()
                assert c.get_seq_length()==p+n
                following=forward(c,tok)
                e.record()
                fore.synchronize()
                end=time.perf_counter()
                assert c.get_seq_length()==p+n+1
        finally:stop.set()
        spans=f.result() if on else []
        overlap=sum(max(0,min(tt,y)-max(start,x))for x,y in spans)
        if on:assert overlap>0 and len(spans)<100
        return dict(on=on,seconds=tt-start,plus_one=end-start,stream_seconds=a.elapsed_time(b)/1000,
            stream_plus=a.elapsed_time(e)/1000,decode_intervals=len(spans),overlap=overlap/(tt-start),
            completed_during=sum(start<y<=tt for x,y in spans),argmax=int(tok.item()),following=int(following.item()))
    with ThreadPoolExecutor(1) as pool:
        offset=75000+card*16000
        for on in (0,1):pair(0,1024,on,offset)
        for p in cfg['prefix']:
            if p:d.build(0,0,p,offset=offset)
            for it,order in enumerate(cfg["order"]):
                sizes=cfg['length'].copy()
                random.Random(481+it+p+card).shuffle(sizes)
                for n in sizes:
                    dest=out/f'{p}-{n}-{it}.json'
                    if dest.exists():continue
                    vals=[pair(p,n,k,offset)for k in order]
                    r=dict(card=card,p=p,n=n,repeat=it,order=order,values=vals,
                           same=all(vals[0][k]==vals[1][k] for k in ('argmax','following')))
                    tmp=dest.with_suffix('.tmp')
                    tmp.write_text(json.dumps(r),encoding="utf8")
                    tmp.replace(dest)
                print(card,p,it,flush=True)
    print('complete',card,torch.cuda.max_memory_allocated(card),flush=True)
if __name__=="__main__":main(int(sys.argv[1]))

