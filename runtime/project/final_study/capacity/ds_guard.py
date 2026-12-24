"""A one-notification recourse surrogate. No task lengths beyond the committed input."""
from time import perf_counter_ns
import random
# A peer has at most one confirmed warm holder. The new flow may choose one.
def pair_value(edges,peer,weight):
    # edges sorted from largest to smallest conditional survival. Peer can be left unmatched.
    best=(weight,0.,-1)
    for h,v in edges[:2]:
        candidate=(v+(weight if h!=peer else 0.),v,h)
        if candidate>best:best=candidate
    return best[0],best[-1]
def test():
    rng=random.Random(31337)
    for n in range(51):
        for _ in range(100):
            a=sorted(((i,rng.random())for i in range(n)),key=lambda x:-x[1])
            k=rng.randrange(-1,n);w=rng.random()if k>=0 else 0.
            val,dest=pair_value(a,k,w)
            brute=max([w]+[v+q for h,v in a for g,q in [(-2,0.),(k,w)] if g!=h])
            assert abs(brute-val)<1e-12
            assert dest<0 or any(t==dest for t,v in a)
    print('PASS 5100 sparse matching comparisons')
def build(parent,mixed,loss,discount,case):
    class Placement(parent):
        def attach_group(self):
            super().attach_group()
            self.proposal=None
        def choose(self,s,need,exclude,src):
            start=perf_counter_ns()
            fresh=src is None
            x=s.calls[0 if fresh else s.k][0]
            slack=self.W['slo']-(self.now-s.t0 if fresh else 0.)
            co=mixed(x);plain=self.g.t_replay(x)
            pool=[];receivers=[]
            self.proposal=None
            # Only use space and work available at this instant. Ignore credit that may refill later.
            bin_id=int((self.now-self.W['t_start'])//30)
            room=self.P['limit']*len(self.live)*self.g.cap-self.mass
            spare=30*self.W['work_frac']*len(self.live)-self.budget_use.get(bin_id,0.)
            can_offer=(not self.admit_q and self.credit>=1 and x+512<=room and
                       (1+self.W['beta_pre'])*plain<=spare)
            for h in self.live.values():
                if h.id in exclude or h.leaving or not h.present or s.id in h.sb:continue
                if h is not src and self.free(h,fresh)<need:continue
                n=len(h.prim)-int(h is src)
                assert n in (0,1)
                t=self.queue(h)+(co if h.ngen else plain)
                p=self.p(h)
                pool.append((h,n,t,p))
                # The old primary's reservation disappears on a committed reset.
                if can_offer and self.free(h,False)+int(h is src)*need>=x+512 and self.queue(h)+max(self.delays)+self.rate<=self.W['slo']:
                    receivers.append((h.id,1.-p))
            if not pool:return
            receivers.sort(key=lambda a:(-a[1],a[0]))
            choices=[]
            for h,n,t,p in pool:
                peer=-1;v=0.
                if n:
                    other=self.S[next(i for i in h.prim if i!=s.id)]
                    if other.sb in self.live and not self.H[other.sb].leaving:
                        b=self.H[other.sb]
                        if self.free(b,True)>=need and self.current_cover(b,other):
                            peer=b.id;v=1.-self.p(b)
                edges=[a for a in receivers[:3] if a[0]!=h.id]
                served,dest=pair_value(edges,peer,v)
                # Cost in expected lost opportunities. The second uncovered job also
                # breaks the all-recovered objective for a shared source.
                collision=n*(1-v)*(1.-(served-v))
                cost=p*(loss-discount*(served-v)+loss*collision)+(self.duration_cost(h,s)if n else 0.)
                fee=self.seat(h,need,False) if fresh and h.sb else 0.
                if case in ('place','guard','simple'):dest=-1
                if case in ('guard','simple'):
                    cost=p*loss*(1+collision)+(self.duration_cost(h,s)if n else 0.)
                    if case=='simple':fee=0.
                if case=='no_pair':cost=p*loss+(self.duration_cost(h,s)if n else 0.);fee=0.
                choices.append(((t>slack,cost+fee,n,t,h is not src,h.id),h,dest))
            key,h,dest=min(choices,key=lambda k:k[0])
            self.birth[s.id]=self.now
            if dest>=0:self.proposal=(s.id,h.id,dest,self.now)
            if self.scoring():
                self.tally.update(calls_made=1,cohost_any=key[2],reset=int(not fresh))
                self.meter_stats['proposed']+=int(dest>=0)
                self.plan_costs.append((perf_counter_ns()-start)*1.e-6)
            return h
        def rank_receiver(self,h,s,hp,amt):
            prior=super().rank_receiver(h,s,hp,amt)
            if s.sb is not None or case=='place':return prior
            return (self.proposal!=(s.id,hp.id,h.id,self.now),)+prior
    return Placement
if __name__=='__main__':test()

