"""Calibrated mixed reservations, common physical takeovers and preemption."""
from fclock import *
from ymeter import meter,reference,DEPS as D0
from epochs import histogram,cell,curve_at
from retain import optimize
DEPS=['../yield27/'+z for z in D0+['ymeter.py']]+['micro.json','gpu2.json','mixed.py','kernel.py','attn.json','fclock.py','paired_gpu.py']
def policy_class(base,kind,billing):
    class Controller(fused(base,billing)):
        def attach_group(self):
            super().attach_group();self.offers={};self.strata={}
        def value(self,s,rho):
            if s.state!='gen' or s.sb_busy or s.id not in self.steps or s.id in self.deferred or s.host not in self.live or s.rec is not None:return
            if self.H[s.host].leaving or self.throttle.get((s.id,s.k),0)>self.now:return
            if self.paused.get(s.id,(0,))[0]>self.now:return
            c=s.ctx;lo=s.sb_len
            if lo>=c:return
            dt=self.steps[s.id];n=max(0,int((self.now-s.gen_start)/dt))
            k=math.floor((self.admission_slack(s)-max(self.delays))/.02)
            if n>=TURN or k<3:return
            covered=limit(lo,c,k)-c
            if covered>=n+128 or limit(c,c,k)<=c+n:return
            key=s.id,s.k
            if key not in self.strata:self.strata[key]=cell(s.calls[s.k][0],s.calls[s.k-1][1]if s.k else 0,s.k)
            _,tail,more=histogram(self.strata[key],n//64*64)
            new=s.sb is None;need=self.since[s.id]+TURN+EXTRA
            top=None
            # Separate a no-competition engine from one that uses a real decode slot.
            possible=[]
            for h in self.live.values()if new else [self.H[s.sb]]:
                if h.id==s.host or h.leaving or h.gone or not h.present or s.id in h.prim or not physical(h,s.id,need):continue
                free=self.free(h,False)-EXTRA*new
                if free<=0:continue
                tied=any(self.S[i].host==s.host for i in h.sb if i!=s.id)
                live=1<=h.ngen<=2 and any(i in self.steps for i in h.prim)
                busy=sum(j.n-j.done for j in h.q if j.kind=='sb')
                left=26000-sum(h.prim.values())-need
                rank=(tied,len(h.prim)>=2,not elastic.fits(h,s.id,need),left<1024,busy>0,len(h.sb),-left,h.id)
                possible.append((rank,free,h,live,busy))
            if not possible:return
            possible.sort()
            choices=(c,) if kind in ('plain','idle','solid') else sorted(set([*range(max(c//1024-1,lo//1024+1)*1024,c,1024),c]))
            for p in choices:
                gross=tariff(lo,p)
                for m in ((0,) if kind=='idle' else (124,)if kind=='plain' else (124,0)):
                    dest=next(((h,busy)for rank,cap,h,live,busy in possible if cap>=p-lo and (not m or live)),None)
                    if not dest:continue
                    h,busy=dest
                    cost=gross if not m else fee(lo,p,m)
                    pay=max(cost,gross)if billing=='gross'else cost
                    eta=cost+((math.ceil((p-lo+busy)/m)+1)*.044 if m else busy*.0003)
                    left=max(covered,n+math.ceil(eta/dt))
                    end=min(TURN,limit(p,c,k)-c)
                    if left>=end:continue
                    current=curve_at(tail,left)-curve_at(tail,end)
                    def future(x):return curve_at(more,min(9000-c,limit(x,c,25)-c))
                    later=max(0.,future(p)-future(lo))
                    val=(current+later)*rho*dt-pay*self.fee
                    if val<=0:continue
                    score=val/pay if kind=='rate' else val
                    if not top or score>top[0]:top=score,val,p,pay,m,h
            if top:
                _,val,p,pay,m,h=top
                self.offers[s.id]=(h,m,pay)
                return val,p,pay
        def propose_log(self,s,p):
            h,m,pay=self.offers.pop(s.id);mem,work,credit=self.inputs();new=s.sb is None
            inc=p-s.sb_len+EXTRA*new
            if (new and not credit) or work<pay or inc>mem:return
            if s.sb is not None and s.sb!=h.id:return
            if self.free(h,False)<inc or not physical(h,s.id,self.since[s.id]+TURN+EXTRA):return
            if s.sb_len>=p:return
            self.author=s.id
            try:
                if self.purchase(s,h,p,m):
                    self.seal['paid']+=1;self.seal['new']+=int(new)
            finally:self.author=None
    return Controller
def build(j,a,pred):
    if a in ('load','shadow'):return meter(reference(j,a,pred))
    kind,place,mode=a.split('_')
    assert kind in ('plain','solid','menu','rate','idle')and place in ('load','joint')and mode in ('gross','marg')
    x=policy_class(make_live(j,'hazard',pred),kind,mode)
    if place=='joint':x=optimize(x,'price')
    return meter(x)
