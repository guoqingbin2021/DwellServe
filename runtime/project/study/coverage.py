"""Exposure-weighted marginal reserve placement under a stream liveness constraint."""
from journal import *
from market import Market
from functools import lru_cache
from math import floor
class Cover(Journal):
    refresh=True
    recalc=True
    def attach_group(self):
        super().attach_group()
        self.sleeping={}
        self.delays=tuple(sorted(costs()['process']))
    def on_gend(self,sid,ep):
        s=self.S[sid]
        if ep==s.epoch and s.state=='gen':
            log=self.books.get(sid)
            if log and self.refresh and self.valid(sid,log)and log.length and s.sb_len==s.ctx and not s.sb_busy:
                h=self.H[s.sb];k=log.length
                if (self.mass+k<=self.P['limit']*len(self.live)*self.g.cap and self.free(h,False)>=k):
                    assert h.sb[sid]==s.ctx+512
                    s.sb_len+=k;h.sb[sid]+=k;self.mass+=k;self.check(h)
                    if self.scoring():self.c['reuse_output']+=k
            self.sleeping[sid]=self.now
        return super().on_gend(sid,ep)
    def active_slack(self,s):
        if s.state!='gen':return -1.
        r=self.calls[self.index[s.id,s.k]]
        return self.W['slo']-r[2]-r[4]
    def begin_copy(self,s):
        if self.recalc and (s.state!='gen'or self.active_slack(s)<self.delays[0]+self.rate):return
        return super().begin_copy(s)
    def optimise(self):
        if self.engine_arm in ['bound','density','full','short']:return super().optimise()
        if self.admit_q or not self.active:return
        if self.engine_arm in ('fresh','reduce','value'):
            # Retain useful progress across calls only while other running calls are not blocked.
            available=int(self.P['limit']*len(self.live)*self.g.cap-self.mass)
            due=sum(s.ctx-s.sb_len+512*(s.sb is None)for s in self.active.values()if self.available(s)and
                    self.active_slack(s)>self.delays[0]+self.rate)
            if due>available:
                prior=sorted((self.sleeping.get(s.id,-1.),s.id)for s in self.active.values()
                    if s.state=='think' and s.sb is not None and not s.sb_busy)
                for t,sid in prior:
                    if available>=due:break
                    prev=self.mass;self.drop_sb(self.S[sid]);available+=prev-self.mass
                    self.c['released_sleeping']+=1
        return super().optimise()
    def candidates(self,s,work,mem,credit):
        if self.engine_arm in ('bound','density'):return super().candidates(s,work,mem,credit)
        if not self.available(s)or s.state!='gen':return []
        new=int(s.sb is None)
        if new and not credit:return []
        slack=self.active_slack(s)
        if slack<self.delays[0]+self.rate:return []
        hp=self.H[s.host]
        risk=self.cached(hp)
        if self.site!='synthetic' and self.history:
            risk=self.estimate(hp,(30,))
        if not risk:return []
        step=self.steps.get(s.id,0.)
        if not step:return []
        # At a uniformly sampled decode phase between completed segments, estimate
        # the number of positions that must be replayed, without observing the actual failure.
        delay=self.hops*self.duration+self.packing+self.extra_lag
        phases=[1+int(delay/step+self.group*(i+.5)/8)for i in range(8)]
        remain=s.ctx-s.sb_len
        def hits(p):
            r=slack-self.g.t_replay(s.ctx-p,p)
            return sum(right(self.delays,r-i*self.rate)for i in phases)
        old=hits(s.sb_len)
        # An absent standby has no usable stream; a new receiver can accommodate a new suffix.
        if new:old=0
        targets={s.ctx}
        if self.engine_arm in ('value','reduce'):
            g=s.calls[s.k][0]
            # Only original per-call input chunk boundaries. Keep the entire prompt as an option.
            for p in range(max(0,s.ctx-g),s.ctx,1024):
                if p>s.sb_len and hits(p)>old:targets.add(p)
        menu=[]
        for p in targets:
            hit=hits(p)-old
            if not hit:continue
            amount=p-s.sb_len+512*new
            if amount>mem:continue
            charge=self.price(s,p)
            if charge>work:continue
            dest=[]
            for h in self.hosts(s,p):
                if self.site=='synthetic'and h.gar==hp.gar:continue
                if h.id not in self.dest_cost:
                    self.dest_cost[h.id]=(self.queue(h),h.ngen,len(h.prim),len(h.sb),self.cached(h))
                q,n,a,b,r=self.dest_cost[h.id]
                # Horizon 30s: charge time until the new prefix can be used, then survival of both sides.
                build=q+charge
                if build>=30.:continue
                value=risk*(1-r)*hit/96*(30-build)/30
                if not new or p==s.ctx:
                    dest.append(((n,a,b,q,r,h.id),h.id,value))
                else:dest.append(((n,a,b,q,r,h.id),h.id,value))
            for rank,hid,v in sorted(dest)[:3]:
                menu.append(Bid(s.id,hid,p,ceil(1e6*charge),amount,new,round(v*1e6)))
        return menu
def run_cover(j,pack,a,measured=True):
    use,k=a.split(':')
    class Device(Cover):
        group=int(k)
        strict=j.get('strict',False)
        speed=j.get('speed',100.)
        recalc=not use.startswith('plain')
        refresh=not use.startswith('plain')
    return runone(j,pack,use.replace('plain','base'),Device)
protect_run.simulate=run_cover
if __name__=='__main__':
    study('cover_dev',dev(),['base.full:4','base.full:2','plain.full:2','base.value:2','base.fresh:2','base.rolling:2','bayes.value:2'],
     'Development only. Same capacity. Two and four-position segments, conservative identical 6.24ms fee per packet. Trace full and adaptive candidates. 30s forecast with 8 phases. Report all.', ['coverage.py'])
