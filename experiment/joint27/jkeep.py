"""Joint bid for a live primary and a backup option.
Estimate deadline loss separately from the first-token feasibility constraint."""
from jfront import *
from jfront import DEPS as D
DEPS=D+['jfront.py']
def join(cls,rule):
    class Joint(cls):
        def mass_at(self,h,i):
            return sum(h.prim.values())-h.prim.get(i,0)+sum(h.sb.values())
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];claim=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[];base=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,claim):continue
                ng=h.ngen;lag=self.queue(h)+(concurrent(x) if ng else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                base.append(((lag>dt,n,self.p(h),lag,not here,h.id),h))
            if not base:return
            best=min(base)[1]
            if len(base)==1:return best
            # Nodes can recover histories even if both regular primary slots are occupied.
            # Price 1 lost option per affected source, with a single additional turn of growth.
            for (key,h) in base:
                late,n,p,lag,away,_=key
                room=26000-sum(h.prim.values())+h.prim.get(s.id,0)
                # A speculative prefix is a sunk cost. Price only what would
                # need to be recomputed on an otherwise viable future promotion.
                damage={};need_free=max(0,claim+self.mass_at(h,s.id)-26000)
                b=room-claim
                live=sum(i!=s.id and i not in self.missed for i in h.prim)
                for i,m in h.sb.items():
                    a=self.S[i]
                    if a.host not in self.live or a.hit or a.host==h.id or self.H[a.host].leaving:continue
                    busy=a.sb_busy;prefix=max(a.sb_len,m-EXTRA if busy else 0)
                    if not prefix:continue
                    if a.state=='think' and a.ctx<9000:
                        req=min(FULL,a.ctx+TURN+EXTRA)
                        recover=limit(prefix,a.ctx,25)
                        if recover<a.ctx:continue
                        prob=min(1.,(9000-a.ctx)/TURN)
                    elif a.state=='gen' and i in self.steps and i in self.since:
                        req=self.since[i]+TURN+EXTRA
                        slack=self.admission_slack(a)-max(self.delays)
                        if slack<=0.:continue
                        pos=a.ctx+max(0,int((self.now-a.gen_start)/self.steps[i]))
                        recover=limit(prefix,a.ctx,math.floor(slack/.02))
                        if recover<pos:continue
                        prob=1.
                    else:continue
                    if req>room:continue
                    # Expected loss of promotion under a uniform one-turn growth envelope.
                    hazard=self.p(self.H[a.host])
                    cut=max(0.,min(1.,1.-(b-req)/TURN))
                    if rule=='binary':cut=float(req>b)
                    eviction=min(1.,need_free/m)
                    if rule=='replace':prob*=min(1.,tariff(0,prefix))
                    if rule=='active' and a.state!='gen':continue
                    damage[a.host]=max(damage.get(a.host,0.),prob*hazard*max(cut,eviction))
                risk=p+sum(damage.values())+live*p*min(1.,lag)
                v=(late,n,risk,lag)
                options.append(((*v,away,h.id),h))
            dest=min(options)[1]
            self.seal['decision']+=1;self.seal['flip']+=int(dest.id!=best.id)
            return dest
    return Joint
def build(j,a,pred):
    mode,place,billing=a.split('_')
    assert mode in ('binary','replace','active','keep') and place in ('joint','load')
    x=protect(ftrack.build(j,'lease_load_'+billing,pred),'both')
    return join(x,mode) if place=='joint'else x
