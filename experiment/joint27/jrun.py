"""Same graph, log replay, physical receiver tests and warm loans for every policy."""
from pathlib import Path
import sys,os
Q=Path(__file__).resolve().parent
sys.path.insert(1,str(Q.parent/'fuse27'))
sys.path.insert(0,str(Q.parent/'restart27'))
sys.path.insert(0,str(Q.parent/'comatch27'))
sys.path.insert(0,str(Q.parent/'yield27'))
from lean import *
import lean,importlib,churn
sys.path.insert(0,str(Q));sys.path.insert(1,str(Q.parent/'fuse27'))
from collections import defaultdict
def fair(j,a,pred):
    cls=make_live(j,'whole' if a=='whole' else 'hazard',pred)
    if a in ('hazard','whole'):return cls
    class Fair(cls):
        def value(self,s,rho):
            if a=='cold' or s.state!='gen' or s.id not in self.steps or s.sb_busy or s.id in self.deferred or s.host not in self.live or s.rec is not None:return
            if self.throttle.get((s.id,s.k),0)>self.now or self.H[s.host].leaving:return
            p=s.ctx
            if a=='short':
                dt=self.steps[s.id];n=max(0,int((self.now-s.gen_start)/dt))
                k=math.floor((self.admission_slack(s)-max(self.delays))/.02)
                if k<3:return
                goal=s.ctx+n+128
                if limit(s.sb_len,s.ctx,k)>=goal:return
                if limit(s.ctx,s.ctx,k)<goal:return
                l,r=0,math.ceil(s.ctx/128)
                while l<r:
                    m=(l+r)//2
                    if limit(m*128,s.ctx,k)<goal:l=m+1
                    else:r=m
                p=min(s.ctx,l*128)
            elif a!='full':raise ValueError(a)
            if p>s.sb_len:
                cost=tariff(s.sb_len,p)
                return (1. if a=='short' else rho),p,cost
    return Fair

def track(parent):
    class Trace(parent):
        def attach_group(self):
            super().attach_group()
            self.track_stats=defaultdict(Counter);self.reasons=[]
        def value(self,s,rho):
            item=super().value(s,rho)
            if s.state=='gen' and s.host is not None and self.scoring():
                key=self.track_stats[s.id,s.k]
                key['poll']+=1
                if item:key['valued']+=1
                elif s.sb_busy:key['busy']+=1
                elif self.admission_slack(s)<=max(self.delays):key['tooLate']+=1
                elif self.throttle.get((s.id,s.k),0)>self.now:key['backoff']+=1
                else:key['skip']+=1
            return item
        def propose_log(self,s,p):
            key=self.track_stats[s.id,s.k]
            n=p-s.sb_len+512*(s.sb is None)
            mem,work,credit=self.inputs()
            before=self.gpu_us
            super().propose_log(s,p)
            if self.gpu_us>before:key['paid']+=1
            elif not credit and s.sb is None:key['noCount']+=1
            elif mem<n:key['memory']+=1
            elif tariff(s.sb_len,p)>work:key['slice']+=1
            elif tariff(s.sb_len,p)*1e6>3068456*self.credit_n-self.gpu_us:key['credit']+=1
            else:key['dest']+=1
        def session_lost(self,s,h):
            if self.scoring():
                self.reasons.append(dict(host=h.id,id=s.id,turn=s.k,kind=s.state,hist=dict(self.track_stats[s.id,s.k])))
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args);z['causes']=self.reasons
            return z
    return Trace

def controller(j,a,pred,flags,module):
    cls=fair(j,a,pred) if a in ('cold','hazard','whole','short','full') else importlib.import_module(module).build(j,a,pred)
    from jrecord27 import observe
    class Measured(page.paired(observe(cls),flags)):
        def attach_group(self):
            super().attach_group()
            assert self.g.t_pre is billed and self.g.t_dec is batched
        def summary(self,*args):
            z=super().summary(*args)
            w=sum(quote(x)+quote(1)*o for s in self.S.values() for x,o,*_ in s.calls)
            total=w+self.seal['id_wire']+self.seal['recovery_wire']
            assert self.wire==0 and total<=self.credit_n*96561068 and self.credit_n==len(self.S)
            self.seal.update(ids_all=total,forward_id=w)
            return z
    return Measured
def run(t):
    swap_table()
    j,k,arms,folder,tag,module,mem=t
    file=Q/folder/f"{j['seed']}-{k}-{mem}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    old_path=P/('repeatmem' if folder.startswith('repeat') else 'realmem')/f"{j['seed']}-{k}.gz"
    orig=d.read(old_path)['rows']
    if folder.startswith('repeat'):
        raw,_=page.new.fresh(j);b,_=d.thin(j,raw,k)
        h=d.mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
    else:b,h=d.stage(j,'dev',k)
    pred=page.checked(j,b,h)
    rows={};ref=None
    grid=[mem,*churn.plan['grid']['base'][1:]]
    with clocks(b),patch.object(d.base,"trace",audit_loan.trace),patch.dict(churn.plan['grid'],{'fixed':grid}):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(graphservice(fallback(controller(j,arm,pred,flags,module),b[0].Job,'off')),audit)
            x,z=d.simulate(j,b,h,'fixed',arm,ref,make)
            if ref is None:ref=z
            old=orig['hazard-off']['row']
            for key in ['N','turns','digest','timing']:assert x['row'][key]==old[key],key
            assert len(flags)==x['row']['N']
            for i,key in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(v&(1<<i))for v in flags.values())==x['row'][key],(i,key)
            if mem==20 and arm in ('hazard','whole'):
                saved=orig[arm+'-off']
                assert saved['detail']==x['detail']
                assert saved['mask']=={str(i):k for i,k in flags.items()}
                assert saved['row']['gpu_us']==x['row']['gpu_us']
            x.update(why=z['why'],seal=z['seal'],audit=audit,mask=flags,diag=z.get('causes',[]),journal=z.get('journal',[]))
            rows[arm]=x
    v.emit(file,dict(tag=tag,rows=rows))
def launch(folder,arms,n,module,ms):
    gridcheck()
    q=Q/folder;q.mkdir(exist_ok=True)
    jobs=[(j,k)for k in [8,4]for j in d.panel()]
    if folder.startswith('repeat'):
        selected={(j['site'],j['day']) for j in d.panel()}
        jobs=[(j,k)for k in [8,4]for phase,j in page.new.heldout()if (j['site'],j['day'])in selected]
    if folder.startswith('test'):jobs=jobs[:1]
    path=q/'lock.json'
    src=[Q/'jrun.py',Q/'plan.json',Q/'jrecord27.py',Q/(module+'.py'),P/'lean.py',P/'realmem/lock.json',P/'repeatmem/lock.json']
    if module!='paired':src.extend([Q/u for u in getattr(importlib.import_module(module),'DEPS',[])])
    v.stable(path,dict(arms=arms,tasks=jobs,mem=ms,module=module,sources={os.path.relpath(f,Q):v.digest(f)for f in src}))
    seq=[(j,k,arms,folder,v.digest(path),module,mem)for mem in ms for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':
    folder,mod,n,ms,*arms=sys.argv[1:]
    launch(folder,arms,int(n),mod,[int(m)for m in ms.split(',')])
