import math
from backup import serial_gap
def endpoint(spans,lo,hi,rate,cap):
    """Longest extension whose old generated positions cost at most cap, never cut input spans."""
    left=math.floor(cap/rate)
    for a,b in spans:
        x=max(lo,a);y=min(hi,b)
        if x>=y:continue
        if y-x>left:return x+left
        left-=y-x
    return hi
def partial(Parent):
    class Progressive(Parent):
        # Suppression of stream activity based on permanent blockage is invalid with a repair path.
        barrier=False
        def optimise(self):
            super().optimise()
            if self.admit_q or not self.active:return
            mem,work,credit=self.inputs()
            if mem<=0 or work<=0:return
            eligible=(s for s in self.active.values()if s.sb is not None and self.available(s)
                         and s.kv>=s.ctx and s.id not in self.held and s.id not in self.sparse)
            for s in sorted(eligible,key=lambda s:(s.ctx,s.id)):
                prior=s.sb_len
                p=endpoint(self.spans[s.id],prior,s.ctx,self.rate,self.threshold)
                if not prior<p<s.ctx:continue
                assert self.price(s,s.ctx)==math.inf
                k=serial_gap(self.spans[s.id],prior,p)
                assert k*self.rate<=self.threshold<(k+1)*self.rate
                fee=self.price(s,p)
                if p-prior>mem or fee>work:continue
                h=next(iter(self.hosts(s,p)),None)
                if h is None:continue
                assert h.id==s.sb and not s.sb_busy
                before=self.mass
                if self.commit(s,h,p):
                    assert self.mass-before==p-prior and s.sb_busy
                    mem-=p-prior;work-=fee
                    if self.scoring():self.effort.update(steps=1,serial=k,paid=fee)
    return Progressive
