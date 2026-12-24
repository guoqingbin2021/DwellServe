"""Measure active CUDA decoding, token-boundary handoff and exact chunked prefill on an A40."""
from safe_plan import *
import sys,os,time,threading
from concurrent.futures import ThreadPoolExecutor
clock=time.perf_counter

def execute(card):
    plan=json.loads((P/'guard.json').read_bytes());assert plan==spec() and card in plan['cards']
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT/'prototype'))
    from gpu import Device,torch,DynamicCache
    torch.cuda.set_device(card)
    assert torch.cuda.mem_get_info(card)[0]>32e9 and 'A40' in torch.cuda.get_device_name(card)
    dev=Device('8B',card);torch.set_num_threads(1)
    dest=P/'guarded'/str(card);dest.mkdir(parents=True,exist_ok=True)
    fore=torch.cuda.Stream(device=card);bg=torch.cuda.Stream(device=card)
    def forward(c,x):
        return dev.net(x.view(1,-1),past_key_values=c,use_cache=True,logits_to_keep=1).logits[0,-1].argmax().reshape(1)
    def clone(cache):
        out=DynamicCache()
        for i,(k,v) in enumerate(cache):out.update(k,v,i)
        return out
    def test(e,arm,base,other,token):
        case=e['plans'][arm]
        cache=clone(base);peer=clone(other)
        active,hold,held,go,finish=[threading.Event()for _ in range(5)]
        tokens=[];end=[];waits=[];hold_start=[];cal=plan["cal"];clipped=False
        def decode():
            with torch.inference_mode(),torch.cuda.device(card),torch.cuda.stream(bg):
                x=dev.pool.new_tensor([token])
                while not finish.is_set() and len(end)<256:
                    if hold.is_set():
                        z=clock();hold_start.append(z);held.set()
                        assert go.wait(120)
                        waits.append(clock()-z)
                    if len(end)==2:active.set()
                    x=forward(peer,x)
                    tokens.append(int(x.item()))
                    end.append(clock())
                assert len(end)>=3 and len(end)<256
        x=dev.pool[e['off']+e['p']:e['off']+e['p']+e['x']]
        torch.cuda.synchronize()
        job=pool.submit(decode)
        wait=0.
        try:
            with torch.inference_mode(),torch.cuda.stream(fore):
                assert active.wait(90)
                start=clock()
                for k,w in enumerate(x.split(1024)):
                    if case is None and arm=='online':
                        case=gate(e,clock()-start,k,True,cal)
                    if case and k==case['start']:
                        z=clock();hold.set();assert held.wait(90);wait=clock()-z
                    if arm in ('online','safe') and hold.is_set():
                        debit=clock()-hold_start[0]+cal['inflate']*e['costs'][k][0]+max(e['step'],cal['step'])
                        if debit>e['available']:
                            hold.clear();go.set();clipped=True
                    h=forward(cache,w)
                    fore.synchronize()
                    if case and k+1==case['end']:
                        hold.clear();go.set()
                tok=int(h.item());at=clock()
        finally:
            finish.set();go.set();job.result()
        torch.cuda.synchronize()
        assert peer.get_seq_length()==e['incp']+len(tokens)
        assert cache.get_seq_length()==e['p']+e['x']
        assert len(waits)==int(bool(case))
        hashed=[]
        for k,v in cache:
            hh=hashlib.sha256()
            for m in (k,v):hh.update(m.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            hashed.append(hh.hexdigest())
        assert len(hashed)==36
        seq=[tok]
        for i in range(8):seq.append(int(forward(cache,h).item()));h=dev.pool.new_tensor([seq[-1]])
        return dict(arm=arm,selected=case,clipped=clipped,elapsed=at-start,wait=wait,pause=sum(waits),max_gap=max(y-x for x,y in zip(end,end[1:])),
          peer_tokens=tokens,progress=sum(start<=t<at for t in end),foreground=seq,kv=hashed,
          joint=at-start<=e['slack'] and sum(waits)<=e['available'],peak=torch.cuda.max_memory_allocated())
    with ThreadPoolExecutor(1) as pool:
        cases=plan['cases'];cases=cases[card*15:]+cases[:card*15]
        for index,e in enumerate(cases):
            path=dest/(str(e['i'])+'.json')
            if path.exists():continue
            dev.caches.clear()
            if e['p']:dev.build(0,0,e['p'],offset=e['off'])
            else:dev.caches[0]=DynamicCache()
            _,token=dev.build(1,0,e['incp'],offset=e['off']+60000)
            order=e['order'][card:]+e['order'][:card]
            trial=[test(e,arm,dev.caches[0],dev.caches[1],token) for arm in order]
            ref=next(t for t in trial if t['arm']=='share')
            for t in trial:
                k=min(len(t['peer_tokens']),len(ref['peer_tokens']))
                t.update(same_head=t['foreground']==ref['foreground'],same_kv=t['kv']==ref['kv'],same_peer=t['peer_tokens'][:k]==ref['peer_tokens'][:k])
            with path.open('x')as f:json.dump(dict(card=card,idx=e['i'],trial=trial),f)
            if index%5==0:print(card,index+1,len(cases),flush=True)
if __name__=='__main__':execute(int(sys.argv[1]))

