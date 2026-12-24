"""Balance fractions of missed opportunities on the observed binary admission menus."""
from decision import *
def fit(values):
    # A unit of spending here is one avoidable primary co-location.
    deltas=sorted((v for v in values if v>0),reverse=True)
    n=len(deltas);total=math.fsum(deltas)
    assert n and total>0
    gain=0.
    for k,v in enumerate(deltas):
        if (k+1)/n >= 1-(gain+v)/total:
            fraction=(1.-gain/total-k/n)/(1/n+v/total)
            used=k+fraction;benefit=gain+fraction*v
            above=sum(x>v for x in deltas);ties=deltas.count(v)
            assert -1e-8<=fraction<=1+1.e-8 and abs(used/n+benefit/total-1.)<1e-8
            assert abs(math.fsum(max(0,x-v)for x in deltas)+used*v-benefit)<1.e-8
            return dict(price=v,n=n,above=above,ties=ties,take=(used-above)/ties,
                       max_gain=total,gain=benefit,fraction_occupied=used/n,protected_gain=benefit/total)
        gain+=v
    raise ValueError('empty')
def balanced(j,mode,learn=None):
    assert mode in ('fit','balanced','no_seat','blind','native')
    model='original' if mode=='native'else 'learned'
    class Balanced(controller(j,'joint',model)):
        def attach_group(self):
            super().attach_group()
            self.observations=[];self.fraction=0.
        def choose(self,s,need,exclude,src):
            begin=perf_counter_ns();first=src is None
            x=s.calls[0 if first else s.k][0]
            slack=self.W['slo']-(self.now-s.t0 if first else 0.)
            plain=self.g.t_replay(x);co=mixed(x)
            choices=[]
            for h in self.live.values():
                stay=h is src
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                if not stay and self.free(h,first)<need:continue
                n=len(h.prim)-int(stay);assert n in (0,1)
                t=self.queue(h)+(co if h.ngen else plain)
                r=self.p(h)
                choices.append((int(t>slack),n,r*LOSS,t,int(not stay),h.id,h))
            if not choices:return
            late=min(z[0]for z in choices)
            low={};best={}
            for l,n,y,t,m,i,h in sorted(choices):
                if l!=late:continue
                if n not in low:low[n]=(y,t,m,i,h,0.)
                if n in best and best[n][0]<y:continue
                cost=0. if mode in ('no_seat','blind')else self.seat(h,need,h is src)
                assert cost>=-1e-9
                candidate=(y+cost,t,m,i,h,cost)
                if n not in best or candidate[:4]<best[n][:4]:best[n]=candidate
            delta=best[0][0]-best[1][0]if len(best)==2 else 0.
            raw=low[0][0]-low[1][0]if len(low)==2 else 0.
            if mode=='fit':
                if self.scoring():self.observations.append((delta,raw))
                price=2*PAIR
            else:price=learn['price']
            def select(x,options,record):
                if len(options)==1:return next(iter(options))
                if x!=price or mode=='fit':return int(x>price)
                if record:self.fraction+=learn['take']
                use=self.fraction>=1.
                if record and use:self.fraction-=1.
                return int(use)
            before=select(raw,low,False)
            chosen=select(delta,best,True)
            total,t,m,i,h,cost=best[chosen]
            if self.scoring():
                self.tally.update(calls_made=1,cohost_any=chosen,switched_by_price=int(i!=low[before][3]),
                    cost=cost,sum_p=self.p(h),colocated_first=int(first and chosen),unavoidable=late,reset=int(not first),
                    gain_cap=max(0.,delta),gained=chosen*max(0.,delta),offered=int(delta>0),took=int(chosen and delta>0))
                self.plan_costs.append((perf_counter_ns()-begin)*1.e-6)
            return h
        def summary(self,*args):
            z=super().summary(*args)
            if mode=='fit':z['observations']=self.observations
            return z
    return Balanced
def gather(j):
    p=R/'fit'/f"menus-{j['seed']}.json.gz"
    if p.exists():return
    z=run(j,balanced(j,'fit'));check(z,old(j))
    persist(p,dict(seed=j['seed'],digest=z['digest'],data=z['observations']))
def parameters():
    q=[r for j in train()for r in read(R/'fit'/f"menus-{j['seed']}.json.gz")['data']]
    return dict(paid=fit([x for x,y in q]),unpaid=fit([y for x,y in q]),total=len(q),source=[j['seed']for j in train()])
if __name__=='__main__':
    launch(gather,train(),9)
    z=parameters()
    (R/'balance.json').write_text(json.dumps(z,indent=2),encoding='utf8')
    print(z)

