"""Bounded reservation. Never withhold an immediately timely placement.
A replica may block a competing late admission for at most a measured unit of work.
The incumbent's priority override, admission, rescue and resource checks still run.
"""
from lease_slot import *
def class_for(j,p,name):
    if name=='online':return mod.make(j,'prior','online')
    if name in ('plain','conserve'):return allot(j,p,{'plain':'free','conserve':'select'}[name])
    filt=name.split('_')[0]
    parent=allot(j,p,'select'if filt=='scarce'else'free')
    class Balance(parent):
        def attach_group(self):
            super().attach_group();self.deferred_at={}
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=1.-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if h.id in exclude or not h.present or h.leaving or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x)if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                risk=self.p(h)
                claim=self.claim_value(h) if n and h.sb else 0.
                # Estimate vulnerability to a primary's next growth and the price of sharing this GPU.
                free_now=26000-sum(h.prim.values())+h.prim.get(s.id,0)-target-sum(h.sb.values())
                damage=claim*(1.+max(0.,min(1.,(TURN+EXTRA-free_now)/(TURN+EXTRA))))
                if name.endswith('idle'):key=(n,bool(h.ngen),damage>0,risk,lag)
                elif name.endswith('fair'):key=(n,damage>0,risk,lag)
                elif name.endswith('rank'):key=(n,risk+damage,lag)
                else:key=(n,damage>0,self.queue(h)>0,risk,lag)
                options.append(((lag>dt,*key,not here,h.id),h,claim))
            if not options:return None
            key,h,claim=min(options,key=lambda a:a[0])
            if (name.endswith(('hold','fair','rank')) and key[0]and stay is None and claim>0
                    and self.overtaking is None and self.now-s.t0>1):
                age=self.now-self.deferred_at.setdefault(s.id,self.now)
                # No untimed capacity reservation. The head remains eligible on the next retry.
                bound=min(self.W['slo'],self.g.t_replay(x))
                if age<bound:return None
            return h
    return Balance
def run(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'balance'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k);p=scores(j)
    rows=execute(j,k,b,h,arms[1:],lambda a:class_for(j,p,a))
    src=read(P/'origin'/name)['rows']
    rows['online']=src['online']
    v.emit(f,dict(tag=tag,rows=rows))
variants=[a+'_'+b for a in ('scarce','regular')for b in ('idle','fair','hold','rank')]
full=prereq+['balance.py']
if __name__=='__main__':launch('balance',['online']+variants,run,int(sys.argv[1]),full)
