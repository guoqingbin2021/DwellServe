"""Graceful drain diagnostic and frozen protection switches. Plain input data only."""
from pathlib import Path
import os,sys,json,hashlib,gzip,tempfile,collections,statistics,math,time
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q.parent/'test27'))
from dispatch import rd,guarded,compact,sw,ORIG,ARMS,ftrack,OFF,C,read,sha,stamp
TASKS=json.loads((C/'lock.json').read_bytes())['tasks']
JOBS=[j for j,k in TASKS if k==4]
assert len(JOBS)==81 and len({j['day'] for j in JOBS})==37
FAC={'Load':ARMS[0],'Joint':ARMS[1]}
def instrument(cls,trace,grace,none):
    class Audit(cls):
        def attach_group(self):
            super().attach_group()
            self.endmark={};self.retiring={};self.gracecards=0.;self.extra_requests=0
        def optimise(self):
            if not none:return super().optimise()
        def value(self,s,rho):
            if not none:return super().value(s,rho)
        def on_hdep(self,i,arg):
            h=self.H[i]
            if grace and h.prim:
                # No new assignments. Preserve incumbents until their final release.
                h.leaving=True
                for sid in list(h.sb):self.drop_sb(self.S[sid])
                self.retiring[i]=self.now;self.extra_requests+=len(h.prim)
                return
            return super().on_hdep(i,arg)
        def on_finishgrace(self,i,arg):
            if i in self.retiring and not self.H[i].prim:
                self.gracecards+=self.now-self.retiring.pop(i)
                self.H[i].dep=self.now
                return super().on_hdep(i,arg)
        def release_primary(self,h,sid):
            z=super().release_primary(h,sid)
            if h.id in self.retiring and not h.prim:self.push(self.now,'finishgrace',h.id,None)
            return z
        def on_gend(self,i,ep):
            s=self.S[i];done=s.state=='done'
            z=super().on_gend(i,ep)
            if not done and s.state=='done':self.endmark[i]=self.now
            return z
        def summary(self,*args):
            t=super().summary(*args)
            assert len(self.endmark)==len(self.S),(len(self.endmark),len(self.S))
            late=set();stalls=collections.Counter();ttfts=collections.Counter();good=0
            for a,_,tt,hit,st,i in self.calls:
                if tt+st>1:late.add(i)
                elif self.W['m0']<=a<self.W['m1']:good+=1
                stalls[i]+=st;ttfts[i]+=tt
            assert not self.retiring,self.retiring
            trace['grace_s']=self.gracecards;trace['grace_claims']=self.extra_requests
            trace['timely_turns']=good
            trace['metrics']={i:[self.wait[i],self.endmark[i]-s.t0,stalls[i],ttfts[i],int(self.endmark[i]<=self.W['m1']),len(s.calls)]for i,s in self.S.items()}
            return t
    return Audit
def single(j,k,method,grace):
    obs=collections.Counter();stats={}
    none=method=='Bare'
    def build(j,a,pred):
        with patch.object(ftrack,'incremental',OFF if none or method.endswith('-off') else ftrack.incremental):
            parent=ORIG(j,FAC.get(method.removesuffix('-off'),ARMS[0]),pred)
            instrumented=instrument(sw.observe(parent,obs),stats,grace,none)
            return guarded(instrumented,2.,obs)
    # replay_day expects even the former no-offer baseline to have an initial flag vector.
    with patch.object(rd,'build',build),tempfile.TemporaryDirectory()as tmp:
        rd.run((j,k,[method],tmp,'evaluation'))
        y=read(Path(tmp)/f"{j['seed']}-{k}-20.gz")['rows'][method]
    r=y['row'];s=y['seal'];n=r['N']
    assert n==len(stats['metrics'])==len(y['mask'])==r['completed']
    assert r['peak']<=26000 and r['gpu_us']<=n*3068456 and s['ids_all']<=n*96561068
    assert not grace or (r['loss']==0 and r['D']==0 and r['E']==0)
    assert not none or not (r['gpu_us'] or obs['serial_started'] or obs['mix_started'])
    assert method not in ['Load-off','Joint-off']or not obs['mix_started']
    spend=obs['serial_dispatched_s']+s.get('actual_extra',0)
    assert spend<=2*n+1.e-6
    y={a:y[a]for a in ['row','mask','detail','why']}
    y.update(stats,used=spend,counts=dict(obs),wire=s['ids_all'])
    return y
def job(params):
    j,k,phase=params
    root=Q/phase;root.mkdir(exist_ok=True)
    name=f"{j['seed']}-{k}.gz";out=root/name
    if out.exists():
        assert read(out)['code']==sha(Path(__file__))
        return 'cached'
    start=time.monotonic()
    runs={}
    if phase=='capacity':
        runs['Bare-safe']=single(j,k,'Bare',True)
    else:
        for m in ['Bare','Joint','Load','Joint-off','Load-off']:
            for grace in (False,True):
                if grace and m=='Bare':continue
                runs[m+('-safe'if grace else '')]=single(j,k,m,grace)
    stamp(out,dict(j=j,k=k,code=sha(Path(__file__)),runs=runs))
    return name,round(time.monotonic()-start,1)
def pool(tasks,n):
    with ProcessPoolExecutor(n) as ex:
        for i,r in enumerate(ex.map(job,tasks,chunksize=1)):
            if i%6==0:print(i+1,len(tasks),r,flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':
        for k in [1,8]:print(job((JOBS[0],k,'capacity')),flush=True)
    elif mode=='capacity':
        pool([(j,k,'capacity')for k in range(1,9)for j in JOBS],int(sys.argv[2]))
    elif mode=='paired':
        lock=json.loads((Q/'load_lock.json').read_bytes())
        pool([(j,k,'paired')for k in lock['selected']for j in JOBS],int(sys.argv[2]))
