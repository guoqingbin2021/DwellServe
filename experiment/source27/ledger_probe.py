"""Passive counters only. The ledger cannot be read by the controller."""
from pathlib import Path
import sys,json,math,gzip,traceback,hashlib
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;C=P.parent/'capacity27'
sys.path.insert(0,str(C))
from trial_run import create,mod,v,prep,base,read,thin,simulate,small
from fresh_bank import fresh
from elastic import FULL,TURN,EXTRA,fits
from service import profile
sys.path.insert(0,str(P))
def stage(j,bank,k):
    if bank=='dev':return prep(j,k)
    if bank=='prev':data,_=fresh(j)
    else:
        from final_bank import fresh as final
        data,_=final(j)
    b,_=thin(j,data,k)
    h=mod.refresh(j,[(g,t,None,m,u) for g,t,end,m,u in b[3]])
    return b,h
def setup(cls,out):
    class Monitor(cls):
        def attach_group(self):
            super().attach_group()
            self.journalled=defaultdict(Counter);self.first_paid={};self.at_event={};self.last_cost=0
            self.post_slot={}
        def label(self,s,host):
            return (host,s.id,max((i for i in range(s.k,0,-1)if s.calls[i][3]),default=0))
        def commit(self,s,h,end):
            old=self.gpu_us;new=s.sb is None;source=s.host;sid=s.id
            ans=super().commit(s,h,end)
            if ans:
                key=self.label(s,source)
                c=self.journalled[key]
                c['start' if new else 'extend']+=1
                c['issue_us']+=self.gpu_us-old
                caller=sys._getframe(1)
                while caller.f_code.co_name=='commit':caller=caller.f_back
                label=caller.f_code.co_filename.replace('\\','/').split('/')[-1]
                c['via_'+label]+=1
                self.first_paid.setdefault(key,self.now)
            else:assert self.gpu_us==old
            return ans
        def block(self,h,j,dt):
            old=self.gpu_us;ans=super().block(h,j,dt)
            if self.gpu_us>old:
                s=self.S[j.sid]
                self.journalled[self.label(s,s.host)]['attach_us']+=self.gpu_us-old
            return ans
        def on_stream_send(self,i,log):
            old=self.gpu_us;wire=self.wire
            ans=super().on_stream_send(i,log)
            if self.wire>wire:
                size=(self.wire-wire)//294912
                assert size in (1,2,4)and self.wire-wire==294912*size
                assert self.gpu_us-old==math.ceil(1e6*profile()[size])
                s=self.S[i];key=self.label(s,log.owner)
                c=self.journalled[key]
                c['send_us']+=self.gpu_us-old;c['wire']+=self.wire-wire
                c['packets']+=1;c['pack_'+str(size)]+=1
                if self.scoring():c['measured']+=self.wire-wire
            else:assert self.gpu_us==old
            return ans
        def session_lost(self,s,h):
            if self.scoring():
                key=self.label(s,h.id);log=self.books.get(s.id)
                target=self.H[s.sb] if s.sb is not None else None
                step=(self.since.get(s.id,s.ctx)+TURN+EXTRA) if s.state=='gen' else FULL
                slot=bool(target is not None and not target.leaving and target.present and len(target.prim)<3 and fits(target,s.id,min(step,FULL)))
                self.at_event[h.id,s.id]=dict(key=key,since=self.now-self.first_paid[key]if key in self.first_paid else None,
                    current=target is not None,slot=slot,building=s.sb_busy,queue=self.queue(target)if target else None,
                    busy=target.ngen if target else None,credit_us=self.credit_n*3068456-self.gpu_us,credit_bytes=self.credit_n*96561068-self.wire)
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args)
            costs=Counter()
            for c in self.journalled.values():costs.update(c)
            assert costs['issue_us']+costs['attach_us']+costs['send_us']==self.gpu_us,(costs,self.gpu_us)
            assert costs['wire']==self.wire
            assert abs(costs['measured']-z['charged_network_gb']*1e9)<10
            events={tuple(r['key']) for r in self.at_event.values()}
            cases=[];bins={0:Counter(),1:Counter()}
            for k,c in self.journalled.items():
                hit=int(k in events);bins[hit].update(c);bins[hit]['epochs']+=1
            for e in z['for_bound']:
                for a in e['loss']:
                    info=self.at_event[e['host'],a['id']];cases.append(info)
            out.update(totals=dict(costs),bins=[dict(bins[h]) for h in [0,1]],cases=cases,
                       flow=z['flow'],wait99=z['meas']['wait99']if 'meas'in z else z['wait_p99'])
            return z
    return Monitor
def audit_one(arg):
    j,folder,tag=arg;f=P/folder/(str(j['seed'])+'.gz')
    if f.exists():assert read(f)['tag']==tag;return
    previous=read(C/'fresh1'/f.name)['rows']['base']
    b,h=stage(j,'prev',4);r={};ref=None
    for mode in ['online','coupled','one']:
        try:
            out={};counter=Counter()
            def make():
                cls=mod.make(j,'prior','online') if mode=='online'else create(j,mode,'base',counter)
                return setup(cls,out)
            x,z=simulate(j,b,h,'base',mode,ref,make)
            if ref is None:ref=z
            assert x['detail']==previous[mode]['detail']and x['row']==previous[mode]['row'],mode
            x['audit']=out;r[mode]=x
        except Exception:
            print('FAIL',j,mode,traceback.format_exc(),flush=True);raise
    v.emit(f,dict(tag=tag,rows=r))
def main(folder,n):
    jobs=read(C/'fresh1/lock.json')['jobs']
    if folder!='audit':jobs=jobs[::120]
    q=P/folder;q.mkdir(exist_ok=True);lock=q/'lock.json'
    v.stable(lock,dict(jobs=jobs,prior=v.digest(C/'fresh1/lock.json'),sources={k:v.digest(P/k) for k in ('ledger_probe.py','plan.json')}))
    z=sorted(jobs,key=lambda j:-read(C/'fresh1'/f"{j['seed']}.gz")['rows']['base']['online']['row']['turns'])
    args=[(j,folder,v.digest(lock))for j in z]
    if n==1:
        for a in args:audit_one(a)
    else:v.pool(audit_one,args,n)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
