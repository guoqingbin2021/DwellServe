"""Passive effective-service, drain and capacity checks. Nothing here chooses a receiver."""
import numpy as np
from collections import Counter
from time import perf_counter_ns
def trace(parent):
    class Audit(parent):
        def attach_group(self):
            super().attach_group()
            self.total_time=Counter()
            self.end_t=0.
            self.decisions=[]
            self.third={}
            self.result_counts=Counter()
        def push(self,t,kind,a,b=None):
            if kind=='chunk' and hasattr(self,'total_time'):
                j,count=b
                # As in the reference ledger, a departure truncates physical service.
                dt=max(0.,min(t,self.H[a].dep)-self.now)
                self.total_time[j.kind]+=dt
            return super().push(t,kind,a,b)
        def try_admit(self,s):
            t=perf_counter_ns()
            ok=super().try_admit(s)
            if self.scoring():self.decisions.append(perf_counter_ns()-t)
            return ok
        def reserve(self,h,s,tok):
            more=s.id not in h.prim and len(h.prim)>=2
            ans=super().reserve(h,s,tok)
            if more:
                if getattr(self,'rebuilding',None)==(h.id,s.id):
                    # Distinct path. No zero-length standby or synthetic promotion.
                    from elastic import safe
                    assert s.hit and s.host is None and s.kv==0 and s.sb is None and h.prim[s.id]>=s.ctx+512
                    assert safe(list(h.prim.values())) and len(h.prim)==3
                    self.result_counts['cold_extra']+=1
                else:
                    assert s.hit and self.claim==h.id and s.kv>0,(s.hit,self.claim,s.kv,h.id,s.state)
                assert sum(h.prim.values())+sum(h.sb.values())<=self.g.cap
                self.third[s.id,s.k]=self.scoring()
                self.result_counts['loans_total']+=1
                if self.scoring():self.result_counts['loans']+=1
            return ans
        def on_gend(self,sid,ep):
            s=self.S[sid]
            ans=super().on_gend(sid,ep)
            if s.state=='done':self.end_t=max(self.end_t,self.now)
            return ans
        def summary(self,*args):
            z=super().summary(*args)
            c=self.result_counts
            c.update(loans=0,loans_total=0,timely_loan_calls=0)
            for sid,k in self.third:
                r=self.calls[self.index[sid,k]]
                if self.third[sid,k] and r[2]+r[4]<=self.W['slo']:c['timely_loan_calls']+=1
            c.update(turns=len(self.calls),all_late=sum(t+u>self.W['slo'] for _,_,t,_,u,_ in self.calls),
                    elapsed=max(0,self.end_t-self.W['m1']),
                    all_service_h=sum(self.total_time.get(k,0)for k in ('rec','lazy','delta'))/3600,
                    admit_p99=float(np.quantile(self.decisions,.99))*1.e-6 if self.decisions else 0.,
                    service_h=self.total_time['call']/3600)
            assert c['turns']==sum(len(s.calls) for s in self.S.values())
            assert c['all_service_h']+1e-8>=z['R']
            z['audit_extra']=dict(c)
            return z
    return Audit
