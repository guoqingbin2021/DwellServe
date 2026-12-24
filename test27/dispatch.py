"""Secondary service caps above the unmodified controller. Every launched
separate chunk consumes its modeled duration. Charge mixed steps by their
increment. No cancellation refunds and no knowledge of future events."""
from pathlib import Path
import sys,json,os,tempfile,gzip,time,hashlib,inspect,collections,math,argparse
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'scope27'))
import switch as sw
from switch import rd,sha,read,ARMS,ORIG,OFF,C,ftrack,lower
import fclock
def stamp(p,z):
    with p.open('xb')as f:f.write(gzip.compress(json.dumps(z,separators=(',',':'),sort_keys=True).encode(),mtime=0))
def guarded(cls,cap,counts):
    class Capped(cls):
        def attach_group(self):
            super().attach_group()
            self.limited=set();self.old_grant=0
        def headroom(self,dt):
            return counts['serial_dispatched_s']+self.seal['actual_extra']+dt<=cap*self.credit_n+1.e-7
        def kick(self,h):
            if self.offering is None and not h.run and not h.gone and h.q and all(j.kind=='sb' for j in h.q):
                j=self.choose_job(h)
                if j.seq not in self.booked:
                    n=min(j.n-j.done,1024);pos=j.p0+j.done
                    dt=ftrack.concurrent(n,pos) if h.ngen else ftrack.billed(n,pos)
                    if not self.headroom(dt):
                        self.limited.add(h.id);counts['wait_solo']+=1
                        return
            return super().kick(h)
        def on_fuse(self,hid,rec):
            h=self.H[hid]
            if self.scheduled.get(hid)==rec and not h.gone and not h.run and h.q:
                j=self.choose_job(h)
                if j.seq in self.booked:
                    dt=fclock.increment(j.p0+j.done,self.booked[j.seq][0])
                    if not self.headroom(dt):
                        self.scheduled.pop(hid,None);self.limited.add(hid);counts['wait_mix']+=1
                        return
            z=super().on_fuse(hid,rec)
            assert self.headroom(0)
            return z
        def push(self,*args,**kw):
            z=super().push(*args,**kw)
            if len(args)>=4 and args[1]=='chunk' and args[3][0].kind=='sb':
                assert self.headroom(0), (self.now,counts['serial_dispatched_s'],self.seal['actual_extra'],self.credit_n,cap)
            return z
        def optimise(self):
            if self.limited and self.old_grant!=self.credit_n:
                stopped=sorted(self.limited);self.limited.clear()
                self.old_grant=self.credit_n
                for i in stopped:
                    if i in self.live:self.kick(self.H[i])
            return super().optimise()
        def value(self,s,rho):
            if not self.headroom(.001):return
            return super().value(s,rho)
    return Capped
def compact(y):
    s=y['seal'];r=y['row']
    assert r['gpu_us']==s.get('checked_prepaid',0) and r['gpu_us']<=r['N']*3068456 and r['completed']==r['N']
    assert s['ids_all']<=r['N']*96561068 and r['peak']<=26000 and r['mean_mem']<=20.00001
    s.pop('sched_us',None)
    return {k:y[k] for k in ('row','seal','mask','detail','why')}
def summarize_trace(arm,y,obs):
    assert y['seal'].get('served',0)==obs['mix_started']
    if arm.startswith('off_'):assert not obs['mix_started']
    y['counts']=dict(obs)
    return y
def run_replay(j,k,arms,build):
    name=f"{j['seed']}-{k}-20.gz"
    with patch.object(rd,'build',build),tempfile.TemporaryDirectory()as tmp:
        rd.run((j,k,arms,tmp,'evaluation'))
        return read(Path(tmp)/name)['rows']
def job(args):
    j,k,cap,out=args;name=f"{j['seed']}-{k}-20.gz"
    target=out/(str(int(cap*100))+'-'+name);digest=sha(Path(__file__))
    if target.exists():
        assert read(target)['code']==digest
        return
    arms=[*ARMS,*['off_'+a for a in ARMS]]
    obs={a:collections.Counter()for a in arms}
    def build(j,a,pred):
        with patch.object(ftrack,'incremental',OFF if a.startswith('off_')else ftrack.incremental):
            cls=sw.observe(ORIG(j,a.removeprefix('off_'),pred),obs[a])
            return guarded(cls,cap,obs[a])
    data=run_replay(j,k,arms,build)
    raw=read(C/name)['rows']
    rows={}
    for a,y in data.items():
        r=y['row']
        assert raw[ARMS[0]]['row']['timing']==r['timing']
        assert obs[a]['serial_dispatched_s']+y['seal'].get('actual_extra',0)<=cap*r['N']+1.e-6
        rows[a]=summarize_trace(a,compact(y),obs[a])
    stamp(target,dict(code=digest,source=sha(C/name),cap=cap,rows=rows))
def runall(jobs,func,n):
    start=time.time()
    with ProcessPoolExecutor(n,initializer=lower)as pool:
        futures=[pool.submit(func,z)for z in jobs]
        from concurrent.futures import as_completed
        for i,f in enumerate(as_completed(futures),1):
            try:f.result()
            except:
                for g in futures:g.cancel()
                raise
            if i%5==0 or i==len(jobs):print('done',i,len(jobs),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    target=BASE/'cost';target.mkdir(exist_ok=True)
    tasks=json.loads((C/'lock.json').read_bytes())['tasks']
    jobs=[(j,k,cap,target)for j,k in tasks for cap in [1.2,2.]]
    if 'smoke'in sys.argv:
        jobs=[a for a in jobs if a[0]['seed']==928700018]
    runall(jobs,job,int(sys.argv[1]))
