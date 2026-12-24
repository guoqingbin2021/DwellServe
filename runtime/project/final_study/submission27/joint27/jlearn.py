"""Visibility of future unprotectable work estimated from two pre-existing training banks only.
The active call exposes its input and previous outputs, never the upcoming length."""
from jkeep import *
from jkeep import DEPS as D
import pathlib,hashlib
HOME=pathlib.Path(__file__).resolve().parent.parent
FILES=['tasks.json','allocation/tasks.json','recovery_design/tasks.json','target27/page_test/tasks.json']
DEPS=D+['jkeep.py']+['../'+p for p in FILES]
def category(x,k,o):
    return (int(x>64)+int(x>512)+int(x>2048)+int(x>4096)+int(x>6144),int(k>0)+int(k>2)+int(k>8)+int(k>24),int(o>64)+int(o>256)+int(o>768))
@lru_cache(1)
def priors():
    data=[json.loads((HOME/f).read_bytes())for f in FILES]
    fit=data[0]+data[1];test=data[2]+data[3]
    for i in range(2):assert not set(str(a[i])for a in fit)&set(str(a[i])for a in test)
    g=defaultdict(Counter)
    for _,task in fit:
        z=0;turns=[];last=0
        for k,(x,o)in enumerate(task):
            reset=z+x>9000 and k>0
            if reset:z=0;x+=2000
            x=min(x,9000);o=min(o,TURN)
            turns.append((category(x,k,last),reset,billed(x,z),concurrent(x,z),o,x+z))
            last=o;z+=x+o
        for i,(key,*_)in enumerate(turns):
            v=Counter(obs=1)
            for t,(_,reset,lo,hi,length,end)in enumerate(turns[i:]):
                if t and reset:break
                v['time']+=length
                v['unavoidable']+=length*(lo+.295>1)
                v['risk']+=length*(hi+.295>1)
                if hi>1>=lo:v['contention']=1
                v['positions']+=end*length
            for n in range(4):g[key[:n]].update(v)
    return g
def prediction(s):
    c=category(s.calls[s.k][0],s.k,s.calls[s.k-1][1]if s.k else 0)
    hist=priors()
    q=next(hist[c[:j]]for j in range(3,-1,-1) if hist[c[:j]]['obs']>=32)
    return q['unavoidable']/q['time'],q['risk']/q['time'],q['contention']/q['obs'],q['positions']/q['time']/12000.
def learned(cls,rule):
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
            hard,mixed,conflict,demand=prediction(s)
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
                # Worst eligible case includes foreground contention. Estimate
                # ready mass from current samples, with a symmetric pseudocount.
                eligible=max(0,self.accounting['seen']-self.accounting['late'])
                ready=(1.+self.accounting['useful']+self.accounting['cold'])/(2.+eligible)
                fail=mixed if n else hard
                remaining=fail+(1.-fail)*(1.-ready)
                own=p*remaining
                external=sum(damage.values())+live*p*min(1.,lag)
                if rule=='alone':v=(late,n,own+external,lag)
                elif rule=='admit':
                    exposed=conflict if n else 0.
                    v=(late,own+external+exposed,n,lag)
                elif rule=='demand':
                    v=(late,n,p*(fail+(1-fail)*demand)+external,lag)
                else:raise ValueError(rule)
                options.append(((*v,away,h.id),h))
            dest=min(options)[1]
            self.seal['decision']+=1;self.seal['flip']+=int(dest.id!=best.id)
            return dest
    return Joint
def build(j,a,pred):
    mode,place,billing=a.split('_')
    assert mode in ('alone','admit','demand') and place in ('joint','load')
    x=protect(ftrack.build(j,'lease_load_'+billing,pred),'both')
    return learned(x,mode) if place=='joint'else x
