"""Physical-state recourse. An unserved suffix may be retired but never refunded.
Prices are joint over compute and incremental reservation, with an option for an unmixed replay."""
from fprotect import *
from fprotect import DEPS as DF
import sys
DEPS=DF+['fprotect.py']
def incremental(base,kind,billing):
    class Step(base):
        def attach_group(self):
            super().attach_group();self.drops={}
        def drop_sb(self,s):
            if s.sb is not None:
                cause='host_exit' if self.H[s.sb].gone or not self.H[s.sb].present else getattr(self,'bump','')
                f=sys._getframe(1)
                while f.f_code.co_name=='drop_sb':f=f.f_back
                why=cause or f.f_code.co_name
                self.drops[s.id]=why
                self.seal['release_'+why]+=1
            return super().drop_sb(s)
        def session_lost(self,s,h):
            if self.scoring() and s.state=='gen' and s.sb is None:
                self.seal['absent_'+self.drops.get(s.id,'na')]+=1
            return super().session_lost(s,h)
        def commit(self,s,h,p):
            if p<=s.ctx:return super().commit(s,h,p)
            old=s.ctx
            assert s.state=='gen' and not s.hit and p<=s.ctx+max(0,int((self.now-s.gen_start)/self.steps[s.id])-1) and p<=12000
            try:
                s.ctx=p
                ok=super().commit(s,h,p)
            finally:s.ctx=old
            if ok:self.seal['extended']+=1
            return ok
        def retire_wait(self,s):
            if s.sb is None or not s.sb_busy or s.sb not in self.live:return
            h=self.H[s.sb];j=self.op.get(s.id)
            if not j or j.seq not in self.booked or h.run is j or j not in h.q or h.ngen:return
            if self.now-self.track.get(s.id,self.now)<1.:return
            # A cancelled fragment cannot still be executing.
            assert j.p0+j.done==s.sb_len and h.sb[s.id]>=s.sb_len+EXTRA
            self.seal['stranded']+=j.n-j.done
            if s.sb_len:
                h.q.remove(j)
                self.mass-=h.sb[s.id]-s.sb_len-EXTRA
                h.sb[s.id]=s.sb_len+EXTRA
                s.sb_busy=False
                self.check(h)
            else:self.drop_sb(s)
        def optimise(self):
            capacity=self.P['limit']*26000*len(self.live)
            self.scarce=sum(s.state=='gen' for s in self.active.values())*8012>capacity
            for s in self.active.values():
                self.retire_wait(s)
                if s.sb is not None and s.state=='gen' and not s.sb_busy and s.id in self.since:
                    if not physical(self.H[s.sb],s.id,self.since[s.id]+TURN+EXTRA) and kind!='stable':
                        self.drop_sb(s);self.seal['unusable']+=1
                if s.sb is not None and s.state=='think' and s.ctx>=9000 and self.mass+FULL>capacity:
                    self.drop_sb(s);self.seal['end_reclaim']+=1
            self.room=capacity
            self.mu=max(0.,self.mass/max(1.,capacity)-.5)*2
            return super().optimise()
        def value(self,s,rho):
            if s.state!='gen' or s.sb_busy or s.id not in self.steps or s.id in self.deferred or s.host not in self.live or s.rec is not None:return
            if self.H[s.host].leaving or self.throttle.get((s.id,s.k),0)>self.now or self.paused.get(s.id,(0,))[0]>self.now:return
            c=s.ctx;lo=s.sb_len;dt=self.steps[s.id];n=max(0,int((self.now-s.gen_start)/dt))
            k=math.floor((self.admission_slack(s)-max(self.delays))/.02)
            if n>=TURN or k<3:return
            covered=limit(lo,c,k)-c
            topcap=max(c,min(12000,(c+max(0,n-1))//128*128)) if not s.hit else c
            if covered>=n+128 or lo>=topcap:return
            idx=s.id,s.k
            if idx not in self.strata:self.strata[idx]=cell(s.calls[s.k][0],s.calls[s.k-1][1]if s.k else 0,s.k)
            _,surv,more=histogram(self.strata[idx],n//64*64)
            new=s.sb is None;need=self.since[s.id]+TURN+EXTRA
            top=None;best_receiver={}
            available=int(self.room-self.mass)-EXTRA*new
            if available<=0:return
            for h in self.live.values()if new else [self.H[s.sb]]:
                if h.id==s.host or h.leaving or h.gone or not h.present or s.id in h.prim or not physical(h,s.id,need):continue
                cap=min(available,self.free(h,False)-EXTRA*new)
                if cap<=0:continue
                tied=any(self.S[i].host==s.host for i in h.sb if i!=s.id)
                left=26000-sum(h.prim.values())-need
                busy=sum(j.n-j.done for j in h.q if j.kind=='sb')
                gen=1<=h.ngen<=2 and any(i in self.steps for i in h.prim)
                lag=self.queue(h)
                for m in ([124,0] if gen else [0]):
                    fragile=len(h.prim)>1 and left<3000
                    risk=self.p(h)
                    rank=(tied,fragile,cap<c-lo,busy>0,len(h.prim)>=2,lag>.05,len(h.sb),risk,-left,h.id)
                    if m not in best_receiver or rank<best_receiver[m][0]:best_receiver[m]=(rank,h,busy,lag,cap)
            for m,(rank,h,busy,q,cap)in best_receiver.items():
                upper=min(topcap,lo+cap)
                if upper<=lo:continue
                cand={upper}
                if self.scarce:
                    cand.add(min(c,upper)) if c>lo else None
                    cand.update(range(max((lo//512+1)*512,(upper//512-4)*512),upper,512))
                for p in sorted(cand):
                    cost=fee(lo,p,m) if m else tariff(lo,p)
                    pay=max(cost,tariff(lo,p))if billing=='gross'else cost
                    eta=cost+q+((math.ceil((p-lo+busy)/m)+1)*.044 if m else busy*.0003)
                    begin=max(covered,n+math.ceil(eta/dt))
                    end=min(TURN,limit(p,c,k)-c)
                    if begin>=end:continue
                    def future(z):return curve_at(more,min(9000-c,limit(z,c,25)-c))
                    immediate=curve_at(surv,begin)-curve_at(surv,end)
                    later=max(0.,future(p)-future(lo))
                    duration=dt*(immediate+later)
                    price=pay*self.fee
                    if kind=='lease' and new:
                        # Occupancy is a stock. Price only the expected residence of incremental positions.
                        price+=duration*self.mu*(p-lo+EXTRA*new)/(self.P['limit']*26000)
                    score=duration*rho-price
                    if score>0 and (not top or score>top[0]):top=score,p,pay,h,m
            if top:
                v,p,pay,h,m=top
                self.offers[s.id]=(h,m,pay)
                return v,p,pay
    return Step

def build(j,a,pred):
    kind,place,billing=a.split('_')
    assert kind in ('lease','stable','track') and place in ('load','joint')
    x=incremental(policy_class(make_live(j,'hazard',pred),'menu',billing),kind,billing)
    return meter(reserve(x,'grow')if place=='joint'else x)
