"""Device adapters for the 3-card foreground pilot. Windows spawn, one private Pipe per child."""
from pathlib import Path
import sys,os,time,hashlib,multiprocessing as mp,json,gzip,traceback
from multiprocessing.connection import wait
Q=Path(__file__).resolve().parent;T=Q.parent/'test27';sys.path.insert(0,str(T))
import net,workers
from workers import boot,step,seed_graph,greedy,receive,clock,prompt,digest,W
from plan import save,sha
def length(i):return (2688,5632,8320)[i%3]
def inputs(i,tok):
    raw=prompt(tok,length(i)-128,892300+i)
    return raw[:-512],raw[-512:]
def ref(folder):
    from tokenizers import Tokenizer
    m,b,g=boot(2,True)
    from mixed import torch
    tok=Tokenizer.from_file(str(W/'tokenizer.json'))
    folder.mkdir(exist_ok=True)
    for i in range(5):
        p=folder/f'{i}.json'
        if p.exists():continue
        raw,ext=inputs(i,tok)
        x=torch.as_tensor(raw,device=m.dev)
        y=[greedy(m,b,g[1,0],x,0,len(x),0)]
        for _ in range(127):y+=step(g[1,0],1)
        history=raw+y+ext
        x=torch.as_tensor(history,device=m.dev)
        out=[greedy(m,b,g[1,0],x,0,len(x),0)]
        for _ in range(391):out+=step(g[1,0],1)
        save(p,dict(input=digest(history),history=y,output=out))
        print('reference',i,flush=True)
def worker(pipe,idx):
    try:
        from tokenizers import Tokenizer
        m,bank,gs=boot(idx,False)
        from mixed import torch,capture,sync
        gs[3,0]=capture(m,bank,3,0)
        tok=Tokenizer.from_file(str(W/'tokenizer.json'))
        seq=torch.zeros(12288,dtype=torch.int64,device=m.dev)
        pipe.send(dict(name=torch.cuda.get_device_name(),version=torch.__version__,device=idx))
        ptr={};have={};alloc={}
        def relocate(layout):
            nonlocal ptr,have,alloc
            if layout==alloc:return 0
            assert sum(layout.values())<=26000
            # Compact old spans, then expand in reverse to avoid overwriting other KV.
            keep=sorted((i for i in layout if i in ptr),key=ptr.get)
            order=keep+sorted(set(layout)-set(keep))
            size={i:min(have.get(i,0),layout[i]) for i in order}
            start={};at=0;touched=0
            for i in order:start[i]=at;at+=layout[i]
            def move(u,v,n):
                if u==v:return 0
                rng=list(range(0,n,256))
                if v>u:rng.reverse()
                for k in rng:
                    stop=min(n,k+256)
                    bank[:,:,v+k:v+stop].copy_(bank[:,:,u+k:u+stop].clone())
                return n
            if any(ptr[i]!=start[i]for i in keep):
                used=0;tmp={}
                for i in keep:
                    tmp[i]=used
                    touched+=move(ptr[i],used,size[i]);used+=size[i]
                for i in keep[::-1]:touched+=move(tmp[i],start[i],size[i])
            ptr,have,alloc=start,size,layout
            return touched
        while True:
            d=receive(pipe,7200)
            if d is None:return
            if 'prime'in d:
                ptr={};have={};alloc={}
                relocate(d['layout']);bank.zero_();sync()
                vals={};begin=clock()
                for i in d['prime']:
                    raw,ext=inputs(i,tok);off=ptr[i];x=torch.as_tensor(raw,device=m.dev)
                    start=clock()
                    out=[greedy(m,bank,gs[1,0],x,0,len(x),off)];tt=clock()-begin
                    for _ in range(127):out+=step(gs[1,0],1)
                    # Seal the completed output block before processing the new input.
                    seq[:len(x)+128].copy_(torch.as_tensor(raw+out,device=m.dev))
                    m.forward(seq,bank[:,:,off:],len(x),len(x)+128,False);sync()
                    have[i]=len(raw)+128
                    vals[i]=dict(ids=raw+out+ext,initial=tt,total=clock()-start)
                pipe.send(vals);continue
            start=clock()
            moved=relocate(d['layout'])
            a=d['active'];b=len(a);q=d.get('task')
            new=None;ys=[];mixed=bool(q and q['mix'])
            msize=124 if mixed else 0
            if q:
                i=q['sid'];lo=q['actual'];hi=q['end'];off=ptr[i]
                assert have[i]>=lo and hi<=alloc[i],(have,alloc,q['kind'],i,lo,hi)
                val=torch.as_tensor(q['ids'],device=m.dev)
                assert len(val)==hi-lo
                if not mixed:
                    assert (hi+127)//128*128<=alloc[i]
                    seq[lo:hi].copy_(val)
                    z=m.forward(seq,bank[:,:,off:],lo,hi,q['last']and q['kind']!='sb')
                    if z is not None:new=int(z.argmax().item())
                have[i]=hi
            if b:
                assert b<=3 and not(mixed and b>2)
                graph=gs[b,msize]
                for k,pos,_ in a:
                    assert have[k]==pos and pos<alloc[k],(have,k,pos)
                    have[k]+=1
                seed_graph(graph,[ptr[k]for k,_,_ in a]+([off]if mixed else []),
                    [pos for _,pos,_ in a]+([lo]if mixed else []),[v for _,_,v in a])
                if mixed:
                    assert lo+124<=alloc[i]
                    graph[1][b:].zero_();graph[1][b:b+len(val)].copy_(val)
                ys=step(graph,b)
            else:assert not mixed
            sync()
            pipe.send(dict(time=clock()-start,moved=moved,decoded=[[r[0],y]for r,y in zip(a,ys)],first=new,
                peak=int(torch.cuda.max_memory_allocated()),ack=(q['end'] if q else None)))
    except BaseException:
        traceback.print_exc()
        raise
    finally:pipe.close()
class Farm:
    real=True
    def __init__(self,reference):
        self.ctx=mp.get_context('spawn')
        self.work={};self.meta={};self.refs={i:json.loads((reference/f'{i}.json').read_bytes())for i in range(5)}
    def boot(self):
        add=[i for i in range(3)if i not in self.work]
        for i in add:
            p,c=self.ctx.Pipe()
            proc=self.ctx.Process(target=worker,args=(c,i));proc.start();c.close()
            self.work[i]=(p,proc)
        for i in add:self.meta[i]=receive(self.work[i][0],240)
    def close(self):
        for p,u in self.work.values():
            if u.is_alive():
                try:p.send(None)
                except OSError:pass
        for p,u in self.work.values():
            u.join(8)
            if u.is_alive():u.terminate();u.join(8)
            p.close()
    def prime(self,sim,loc):
        start=clock()
        for i,(p,_)in self.work.items():p.send(dict(prime=[s for s,h in loc.items()if h==i],layout=dict(sim.H[i].prim)))
        ans={}
        for p,_ in self.work.values():ans.update(receive(p,180))
        self.primes={i:digest(v['ids']) for i,v in ans.items()}
        return ans,clock()-start
    def go(self):self.begin=clock()
    def now(self):return clock()-self.begin
    def round(self,cmd):
        for i,d in cmd.items():self.work[i][0].send(d)
        v={i:receive(self.work[i][0],60) for i in cmd}
        for i,d in cmd.items():
            if 'task'in d:assert v[i]['ack']==d['task']['end']
        return v
    def kill(self,h):
        p,u=self.work.pop(h)
        assert u.is_alive()
        a=clock();u.terminate();b=clock()
        assert wait([u.sentinel],60)
        u.join(8);end=clock()
        assert u.exitcode not in (None,0)
        p.close()
        return dict(detection=end-a,request=b-a,exitcode=u.exitcode)
    def validate(self,lost,history):
        result={}
        for i,t in history.items():
            seq=t[length(i):]
            gold=self.refs[i]['output']
            equal=[a==b for a,b in zip(seq,gold)]
            n=lost[i]['n']if i in lost else len(seq)
            result[i]=dict(history=self.primes[i]==self.refs[i]['input'],original=all(equal[:n]),
                same=all(equal) and len(seq)<=len(gold),tokens=seq,match8=len(seq)>=n+8 and all(equal[n:n+8]))
        return result
def execute(root,reference):
    from rounds import run,schedule
    from rounds import save as save_run
    root.mkdir(exist_ok=True)
    save(root/'schedule.json',dict(plan=sha(Q/'controller_plan.json'),source={n:sha(Q/n)for n in ['resident.py','rounds.py','controlled.py']},jobs=schedule()))
    farm=Farm(reference)
    try:
        for i,j in enumerate(schedule()):
            if (root/f'{i:02d}.gz').exists():continue
            farm.boot()
            z=run(j,farm);z['hardware']=farm.meta
            save_run(root,i,z)
    finally:farm.close()
if __name__=='__main__':
    if sys.argv[1]=='reference':ref(Q/'reference')
    else:execute(Q/sys.argv[1],Q/'reference')
