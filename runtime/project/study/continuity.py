"""Prevent one expensive stale backup from crowding out many live histories."""
from islands import *
from journal import Log
class Continuity(Retain):
    def drop_sb(self,s):
        if s.sb is not None:self.op.pop(s.id,None)
        return super().drop_sb(s)
    def check(self,h):
        super().check(h)
        assert all(self.S[sid].sb==h.id and n>=512+self.S[sid].sb_len for sid,n in h.sb.items())
    horizon=False
    threshold=0.
    gated=False
    def select_size(self,s):
        k=super().select_size(s)
        if self.horizon and not k and s.ctx<9000:return 4
        return k
    def begin_copy(self,s):
        if not self.horizon:return super().begin_copy(s)
        if s.state!='gen' or s.id in self.books or not self.segments.get(s.id) or s.sb is None or s.id not in self.steps:return
        if s.host not in self.live or s.sb not in self.live or self.H[s.host].leaving or self.H[s.sb].leaving:return
        self.set_rate(self.segments[s.id])
        log=Log(s.host,s.sb,s.ctx,(s.epoch,s.k,s.gen_start),self.steps[s.id])
        self.books[s.id]=log
        if self.active_slack(s)<min(self.delays)+self.rate:self.c['deferred_intent']+=1
        self.schedule(s.id,log)
    def price(self,s,p):
        if self.threshold:
            missing=sum(n for t,n,kind in self.pieces(s,s.sb_len,p,s.sb) if kind==1)
            if missing*self.rate>self.threshold:
                self.c['skip_history']+=1
                return float('inf')
        return super().price(s,p)
    def summary(self,*a):
        r=super().summary(*a);r['skip_history']=self.c['skip_history'];r['deferred_intent']=self.c['deferred_intent']
        return r
def protect_history(j,pack,a,measured=True,cut=None,perturb=False):
    loc,flags=a.split('~')
    class Model(Continuity):
        mode=flags
        early='e'in flags
        location=loc
        target_mode='full'
        mem_pct=20
        compute_pct=12
        speed=100
        append_fee=append_cost()
        horizon='h'in flags
        gated=not horizon
        threshold=1. if 'p'in flags else 3.6 if 'b'in flags else 0.
    x=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:x.update(arm=a,location=loc)
    return x
protect_run.simulate=protect_history
FF=IFILES+['continuity.py']
if __name__=='__main__':
    study('continuity_checked',sample(),['bound~'+x for x in ('e','ep','ehp','ezih','ezip','ezihp','ezihb')],
          'Development at reference resource level. p: decline stale history if its serial portion alone exceeds one SLO before interference. b: alternative single GPU share of one 30s period. h: keep logging for future eligible turns even if this call has no spare recovery time. Identical accounting.',FF)

