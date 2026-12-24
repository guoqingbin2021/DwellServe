"""Online protection admission. The only predictors come from closed visits on preceding days."""
import math
from elastic import FULL,TURN,EXTRA,fits
from profile_cost import mixed
from service import UNIT,profile
def admission(parent,mode,caps,log):
    """K-V continuation reserve. Reject at every price/commit path, irrespective of trigger."""
    joint=mode in ('coupled','place')
    pressure=mode in ('account','coupled','quota')
    focus=mode in ('account','coupled','priority')
    class Gate(parent):
        def attach_group(self):
            super().attach_group()
            self.reservations={}
            self.cost_unit=math.ceil(profile()[4]*1e6)/4
        def drop_sb(self,s):
            self.reservations.pop(s.id,None)
            return super().drop_sb(s)
        def room(self,s,quote):
            # Protect a quarter of the 512-slot log at a time. This is a routing preference.
            # Both the exact packet bill and the original working-memory limits remain mandatory.
            k=128;peers=sum(i!=s.id and self.S[i].sb is not None for i in self.reservations)
            us=self.credit_n*caps[0]-self.gpu_us-math.ceil(quote*1e6)
            wire=self.credit_n*caps[1]-self.wire
            return min(us/(k*self.cost_unit),wire/(k*2*UNIT))-peers
        def offered(self,s,fee):
            if s.sb is not None or s.host is None:return True
            if not math.isfinite(fee):return False
            if pressure and self.room(s,fee)<1:return False
            if not focus:return True
            scores=[self.p(h)for h in self.live.values() if h.present and not h.leaving and h.prim]
            if not scores:return False
            risk=self.p(self.H[s.host])
            # Shadow price based on the bottleneck share already spent. Fewer high-risk epochs
            # qualify as unspent credits approach the continuation reserve.
            used=max(self.gpu_us/caps[0],self.wire/caps[1])/max(1,self.credit_n)
            q=max(.0,min(.95,used))
            scores.sort()
            threshold=scores[min(len(scores)-1,int(len(scores)*q))]
            return risk>=threshold and risk>0
        def price(self,s,end):
            fee=super().price(s,end)
            return fee if self.offered(s,fee)else math.inf
        def commit(self,s,h,end):
            new=s.sb is None
            if new and not math.isfinite(self.price(s,end)):return False
            ok=super().commit(s,h,end)
            if ok and new:
                self.reservations[s.id]=self.now
                log['admit']+=1
            return ok
        def choose_live(self,s,exclude,stay):
            if not joint:return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                # Risk of losing an active call plus risk on backups displaced by this placement.
                need=target-self.free(h,False)-h.prim.get(s.id,0)
                penalty=0.
                for sid in sorted(h.sb,key=h.sb.get):
                    if need<=0:break
                    v=self.S[sid]
                    if v.host in self.live:penalty+=self.p(self.H[v.host])
                    need-=h.sb[sid]
                options.append(((lag>dt,self.p(h)+penalty,n,lag,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1] if options else None
    return Gate
