"""Schedule front work using only outstanding jobs and public completion history.
An exclusive prefill pays an interruption on the decoding task, never a speed credit."""
from ftrack import *
import ftrack,fcontrol
from jkeep import join,DEPS as D
DEPS=D+['jkeep.py']
def protect(base,how):
    class Front(base):
        def attach_group(self):
            super().attach_group();self.missed=set();self.barriers={}
        def log(self,s,aff):
            r=super().log(s,aff)
            assert s.id not in self.missed
            return r
        def resume_gen(self,s):
            r=super().resume_gen(s)
            assert s.id not in self.missed
            return r
        def pick(self,h):
            if len(h.q)==1 or how=='solo':return self.choose_job(h)
            if any(j.kind not in ('sb','call')for j in h.q):return self.choose_job(h)
            q=[j for j in h.q if j.kind=='call']
            if len(q)<2:return self.choose_job(h)
            def key(j):
                s=self.S[j.sid];d=self.W['slo']+s.call_t
                cost=billed(j.n-j.done,j.p0+j.done)
                return self.now+cost>d,d,j.seq
            return min(q,key=key)
        def exclusive(self,h,j):
            if h.ngen!=1 or how=='order':return
            here=self.residents(h)
            if len(here)!=1:return
            u=here[0]
            if u.id not in self.steps or u.hit or self.paused.get(u.id,(0,))[0]>self.now:return
            s=self.S[j.sid]
            if j.ep!=s.epoch:return
            slack=self.W['slo']-(self.now-s.call_t)
            n=j.n-j.done;lo=j.p0+j.done
            if n<=0 or slack<=0 or concurrent(n,lo)<=slack or billed(n,lo)>slack:return
            p=self.admission_slack(u)
            # Any unfinished decode step is charged conservatively. The pausing
            # call must retain its own deadline, including all old stalls.
            dt=self.steps[u.id];age=(self.now-u.gen_start)/dt
            wait=(math.ceil(age-1.e-8)-age)*dt
            if billed(n,lo)+wait>slack:return
            fee=billed(min(1024,n),lo)
            if p<fee+1.e-7:return
            if how=='min' and n>1024:
                # If one later chunk is both sufficient and less costly, defer.
                now=concurrent(n,lo)
                for i in range(1024,n,1024):
                    z=min(n-i,1024);cost=billed(z,lo+i)
                    if cost<fee and now-concurrent(z,lo+i)+cost+dt<=slack:return
            if how=='lock' and u.sb_len and p>max(self.delays):
                if p<fee+max(self.delays):return
            if how=='strict' and p<fee+max(self.delays):return
            if wait>1.e-6:
                token=(u.id,u.k,u.epoch,self.now+wait)
                self.barriers[h.id]=token;self.push(self.now+wait,'barrier',h.id,token)
                self.seal['barrier_wait']+=wait
                return False
            return u,fee
        def on_barrier(self,i,t):
            h=self.H[i]
            if self.barriers.get(i)!=t:return
            del self.barriers[i]
            if h.present and not h.gone:self.kick(h)
        def kick(self,h):
            if self.offering is not None or h.run is not None or h.gone or not h.q:return super().kick(h)
            if h.id in self.barriers:return
            j=self.pick(h)
            if j.kind!='call' or any(x.kind not in ('call','sb')for x in h.q):return super().kick(h)
            old=j.dl;head=self.choose_job(h)
            if j is not head:j.dl=min(j.dl,head.dl-1.)
            try:
                hold=self.exclusive(h,j)
                if hold is False:return
                if hold:h.ngen-=1
                try:r=super().kick(h)
                finally:
                    if hold:h.ngen+=1
                if h.run is not j:
                    assert not hold
                    return r
                if head is not j:self.seal['priority_dispatch']+=1
                if hold:
                    u,fee=hold;paid=h.busy_until-self.now
                    assert 0<paid<=fee+1.e-6
                    u.gen_start+=paid;u.gen_end+=paid
                    self.paused[u.id]=(h.busy_until,u.k,u.epoch)
                    self.calls[self.index[u.id,u.k]][4]+=paid
                    self.seal['suspends']+=1;self.seal['held_s']+=paid
                return r
            finally:j.dl=old
    return Front
def build(j,a,pred):
    mode,place,billing=a.split('_')
    assert mode in ('fair','min','lock')
    x=protect(ftrack.build(j,'lease_load_'+billing,pred),mode)
    if place=='joint':x=join(x,'keep')
    return x
