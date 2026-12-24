"""Estimate preventable late calls per occupied pair-second under the existing foreground guard."""
from run_marginal import *
def capture(j):
    dest=R/'training'/f"{j['seed']}.json.gz"
    if dest.exists():return
    class Observe(make_controller('bound','safe')):
        def attach_group(self):
            super().attach_group()
            self.joined=0.;self.paircalls={}
        def account(self,t):
            delta=min(t,self.W['m1'])-max(getattr(self,'now',t),self.W['m0'])
            if delta>0:self.joined+=delta*sum(len(h.prim)==2 for h in self.live.values())
            return super().account(t)
        def enqueue(self,h,job):
            if self.scoring() and job.kind=='call' and len(h.prim)==2:
                s=self.S[job.sid]
                if s.k:
                    self.paircalls[s.id,s.k]=(self.now-s.call_t,self.g.t_replay(job.n,job.p0),mixed(job.n,job.p0),h.ngen)
            return super().enqueue(h,job)
        def summary(self,*args):
            z=super().summary(*args)
            c=Counter()
            for key,(lag,t,u,n) in self.paircalls.items():
                r=self.calls[self.index[key]]
                c['pair']+=1
                c['nominal']+=int(t<=1<u and n>0)
                if r[3] or r[2]+r[4]<=1:continue
                c['late']+=1
                if t+lag<=1:
                    c['feasible_solo']+=1
                    c['unpaused_mixed_late']+=int(t<=1<u and n>0)
            z.update(profile2=dict(seconds=self.joined,**c))
            return z
    v=run(j,Observe);check(v,old(j))
    assert v['D']==read(R/'fit'/f"{j['seed']}.json.gz")['stats']['D']
    persist(dest,dict(seed=j['seed'],digest=v['digest'],**v['profile2']))
def parameters2():
    data=[read(R/'training'/f"{j['seed']}.json.gz")for j in train()]
    z=sum([Counter({k:v for k,v in row.items()if k not in ('seed','digest')}) for row in data],Counter())
    assert z['seconds']>0
    return dict(z,rate=z['feasible_solo']/z['seconds'])
if __name__=='__main__':
    (R/'training').mkdir(exist_ok=True)
    launch(capture,train(),9)
    print(parameters2())


