"""Joint bid for a live primary and a backup option.
Estimate deadline loss separately from the first-token feasibility constraint."""
from jfront import *
from jfront import DEPS as D
DEPS=D+['jfront.py']
def join(cls,rule):
    class Joint(cls):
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
                harm={};tight=0
                for i,m in h.sb.items():
                    a=self.S[i]
                    if a.host not in self.live or a.state!='gen' or i not in self.since or i not in self.steps:continue
                    req=self.since[i]+TURN+EXTRA
                    if req>room:continue
                    slack=self.admission_slack(a)-max(self.delays)
                    if slack<=0:continue
                    pos=a.ctx+max(0,int((self.now-a.gen_start)/self.steps[i]))
                    reach=max(a.sb_len,m-EXTRA if a.sb_busy else 0)
                    if reach==0 or limit(reach,a.ctx,math.floor(slack/.02))<pos:continue
                    # Existing hardware capacity loss or newly introduced queueing risk.
                    deficit=room-claim-req
                    loss=float(deficit<0)
                    if deficit>=0 and n:loss=max(0.,1.-deficit/TURN)
                    if lag>0 and limit(a.sb_len,a.ctx,math.floor((slack-lag)/.02))<pos:
                        loss=max(loss,min(1.,lag/max(.02,slack)))
                    harm[a.host]=max(harm.get(a.host,0.),loss*self.p(self.H[a.host]))
                damage=sum(harm.values())
                live=sum(i!=s.id and i not in self.missed for i in h.prim)
                early=(lag+max(self.delays)>dt)
                conflicts=int(s.id not in self.missed and live>0)
                if rule=='safe':v=(late,n,early,p+damage,lag)
                elif rule=='split':v=(late,n,conflicts,p+damage,lag)
                elif rule=='charge':
                    # Opportunity cost of an extra primary when advertising a host as a reserve.
                    v=(late,n,p*(1.+int(early))+damage,lag)
                elif rule=='slack':v=(late,n,p+damage+live*p*min(1.,lag),lag)
                else:raise KeyError(rule)
                options.append(((*v,away,h.id),h))
            dest=min(options)[1]
            self.seal['decision']+=1;self.seal['flip']+=int(dest.id!=best.id)
            return dest
    return Joint
def build(j,a,pred):
    mode,place,billing=a.split('_')
    assert mode in ('split','safe','charge','slack') and place in ('joint','load')
    x=protect(ftrack.build(j,'lease_load_'+billing,pred),'both')
    return join(x,mode) if place=='joint'else x
