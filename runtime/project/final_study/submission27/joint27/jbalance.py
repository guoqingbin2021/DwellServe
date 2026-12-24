"""Minimize stalled service subject to one or two viable deadlines.
For runs of consecutive exclusive chunks, pay up to one decode step to align.
Re-plan after each actual chunk. Only the first (possibly non-exclusive) action is binding.
"""
from jpair import *
from jpair import DEPS as D
DEPS=D+['jpair.py']
@lru_cache(80000)
def plans(n,lo):
    alternatives=[(0.,0.,0,False,False)]
    for i in range(0,n,1024):
        t=min(n-i,1024);a=billed(t,lo+i);b=concurrent(t,lo+i)
        alternatives=[(p+(a if stop else 0.),q+(a if stop else b),runs+(stop and not last),stop if not i else start,stop)
                      for p,q,runs,start,last in alternatives for stop in (True,False)]
    return sorted(alternatives)
def balanced(parent,style):
    class Balance(parent):
        def exclusive(self,h,j):
            if h.ngen!=1:return
            residents=self.residents(h)
            if len(residents)!=1:return
            u=residents[0];s=self.S[j.sid]
            if u.id not in self.steps or u.hit or self.paused.get(u.id,(0,))[0]>self.now or j.ep!=s.epoch:return
            d=self.W['slo']-(self.now-s.call_t)
            n=j.n-j.done;lo=j.p0+j.done
            if n<=0 or billed(n,lo)>d:return
            p=self.admission_slack(u);step=self.steps[u.id]
            if p<=0:return
            lag=max(self.delays)+.06
            age=(self.now-u.gen_start)/step
            wait=max(0.,(math.ceil(age-1.e-8)-age)*step)
            # A previous call's failure cannot change the status of this call.
            # An incumbent with an actionable replica has a concrete option at risk.
            protect=0.
            if style in ('pair','cover') and u.sb in self.live and u.sb_len:
                pos=u.ctx+max(0,math.floor(age))
                if physical(self.H[u.sb],u.id,self.since[u.id]+TURN+EXTRA):
                    protect=max(self.delays)+tariff(u.sb_len,max(pos,u.sb_len))
                    if protect>p:protect=0.
            goals=[(d,p)]
            if style!='simple' and billed(n,lo)+wait<=d-lag:goals.insert(0,(d-lag,p-protect))
            if concurrent(n,lo)<=goals[0][0]:return
            if style=='cover' and protect:goals[-1]=(d,p-protect)
            for deadline,limit_hold in goals:
                for pause,cost,runs,start,last in plans(n,lo):
                    if pause>limit_hold-1e-7:break
                    delay=wait if start else 0.
                    if cost+delay+step*(runs-int(start))>deadline:continue
                    if not start:return
                    if wait>1.e-6:
                        token=(u.id,u.k,u.epoch,self.now+wait)
                        self.barriers[h.id]=token;self.push(self.now+wait,'barrier',h.id,token)
                        self.seal['barrier_wait']+=wait
                        return False
                    return u,billed(min(n,1024),lo)
    return Balance
def build(j,a,pred):
    mode,place,billing=a.split('_')
    x=protect(ftrack.build(j,'lease_load_'+billing,pred),'both')
    if place=='joint':x=join(x,'slack')
    return balanced(x,mode)
