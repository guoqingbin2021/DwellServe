"""Count addressable conflicts on development jobs with no actions. Capture current inputs only."""
import os,sys,math,json,gzip,collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
S=P.parent
sys.path.insert(0,str(S))
import readiness_panel as panel
import joint_local as lab
import decision_fork as d
from profile_cost import mixed,factor
from itertools import accumulate
from collections import Counter
def costs(m,j):
    return [(m.g.t_pre(n,j.p0+i),mixed(n,j.p0+i)) for i in range(j.done,j.n,1024)
        for n in [min(j.n-i,1024)]]
def head(m,h):
    if h.gone or h.run or not h.q or h.ngen!=1:return
    j=min(h.q,key=lambda j:(j.kind=='sb',j.dl,j.seq))
    if j.kind!='call':return
    t=m.S[j.sid]
    if t.host!=h.id or t.epoch!=j.ep:return
    active=[m.S[k]for k in h.prim if k!=j.sid and m.S[k].state=='gen' and m.S[k].host==h.id]
    if len(active)!=1 or active[0].id not in m.steps:return
    s=active[0]
    return j,t,s
def count(j):
    hits=[];cc=Counter()
    class Log(panel.algo.controller('risk_both')):
        def kick(self,h):
            z=head(self,h)
            if z and self.scoring():
                job,t,s=z
                if job.done==0:
                    c=costs(self,job)
                    now=self.now
                    slack=self.W['slo']-(now-t.call_t)
                    debit=self.admission_slack(s)
                    total=sum(y for x,y in c)
                    single=sum(x for x,y in c)
                    step=self.steps[s.id]
                    cc['busy']+=1
                    if total>slack:
                        cc['miss']+=1
                        if single<=slack:cc['solo_ok']+=1
                        if single+step<=slack:
                            cc['wait_ok']+=1
                            if single<=debit:cc['all']+=1
                            opt=[(sum(x for x,y in c[i:k]),i,k) for i in range(len(c))for k in range(i+1,len(c)+1)
                                if total+step-sum(y-x for x,y in c[i:k])<=slack and sum(x for x,y in c[i:k])<=debit]
                            if opt:
                                cc['any']+=1;cc['prefix']+=any(i==0 for _,i,k in opt)
                                cc['suffix']+=any(k==len(c) for _,i,k in opt)
                            hits.append(dict(seed=j['seed'],sid=t.id,k=t.k,inc=s.id,costs=c,x=job.n,p=job.p0,
                                incp=s.ctx,slack=slack,available=debit,step=step,option=min(opt,default=None)))
            return super().kick(h)
    v=lab.compare(j,Log)
    ref=d.readz(lab.HOME/'live-check'/f"{j['seed']}-risk_both.json.gz")
    assert all(v[k]==ref[k] for k in d.KEYS) and v['exits_detail']==ref['exits_detail']
    cc.update(N=v['N'],A=v['A'],D=v['D'],calls=v['calls'])
    return dict(seed=j['seed'],site=j['site'],counts=cc,examples=hits)
def save(p,v):
    p.write_bytes(gzip.compress(json.dumps(v,sort_keys=True,allow_nan=False,default=lambda a:a.item()).encode(),mtime=0))
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
if __name__=='__main__':
    with ProcessPoolExecutor(15) as pool:
        rows=list(pool.map(count,lab.tasks()))
    save(P/'opportunities.json.gz',rows)
    for sel in [False,True]:print(sum((v['counts']for v in rows if (v['site']=='synthetic')==sel),Counter()),flush=True)

