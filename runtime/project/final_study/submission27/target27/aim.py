"""Causal protection and receiver reservation. No access to future calls, clocks of departure, or optimizer labels."""
from driver import *
from receiver import couple
from landmarks import scores
from offer27 import repair
from service import profile
from decision import prob5
def policy(j,p,mode,kind):
    parent=repair(j,'opportunity' if mode.endswith('gate') else 'immediate')
    class Target(couple(parent,kind)):
        def attach_group(self):
            super().attach_group()
            self.fresh_risk={}
        def p(self,h):
            if mode=='legacy' or self.fresh_risk is None:return super().p(h)
            tick=int(self.now//60)*60
            if (h.id,tick)not in p:return super().p(h)
            if (h.id,tick)not in self.fresh_risk:
                a,b,c,d=p[h.id,tick]
                # Declarations are optional. P(20min) is turned into a 5min constant-hazard equivalent.
                if mode.startswith('masked'):a,b=c,d
                if mode.startswith('short'):value=a
                else:value=.7*a+.3*(1-(1-b)**.25)
                self.fresh_risk[h.id,tick]=prob5(value)
            return self.fresh_risk[h.id,tick]
        def choose_live(self,s,exclude,stay):
            if mode in ('legacy','fixedgate','maskedfixedgate'):
                vals=self.fresh_risk
                self.fresh_risk=None
                try:return super().choose_live(s,exclude,stay)
                finally:self.fresh_risk=vals
            return super().choose_live(s,exclude,stay)
        def permit_context(self,s,source,end):
            if mode.endswith('gate'):return super().permit_context(s,source,end)
            if s.state!='queued':return False
            if s.sb is not None:return True
            r=self.p(source)
            if r<=0:return False
            gap=sum(b-a for a,b in self.spans.get(s.id,())if a<end)
            if gap*self.rate>1:return False
            peers=[self.p(h)for h in self.live.values() if h.present and not h.leaving and h.prim]
            if not peers:return False
            if mode in ('short','masked','current','legacy'):return len(peers)*r>=sum(peers)
            # Expected failure mass during the residual context, discounted if a current hole cannot be filled.
            # Compare to live peers using a dual price proportional to depletion of each credit account.
            t=min(1.,max(.12,(12000-end)/7400))
            g=self.gpu_us/max(1,self.credit_n*3068456);w=self.wire/max(1,self.credit_n*96561068)
            fee=self.g.t_replay(end)+self.rate*gap
            block=math.ceil(profile()[4]*1.e6)*128/1.e6
            gpu=(fee+block)/3.068456;ref=(.5+block)/3.068456
            bytes_=512*294912/96561068
            weight=(.05+gpu*g+bytes_*w)/(.05+ref*g+bytes_*w)
            slope=.7+max(0,max(g,w)-.65)*3.5
            # Supply is shared by all current owners. A completed copy is continued ahead of new starts.
            return (1-(1-r)**t)>=sum(peers)/len(peers)*weight*slope
    return Target
def make(j,p,arm):
    if arm=='online':return mod.make(j,'prior','online')
    if arm=='queue':return protect(j,'queue')
    a,k=arm.split('-')
    return policy(j,p,a,k)
def go(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'aim'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k);p=scores(j)
    assert set(h)==set(p)
    rows=execute(j,k,b,h,arms[2:],lambda a:make(j,p,a))
    src=read(P/'origin'/name)['rows']
    rows.update({a:src[a]for a in ('online','queue')})
    v.emit(f,dict(rows=rows,tag=tag))
if __name__=='__main__':
    arms=['fixedgate-none','maskedfixedgate-none','blendgate-none','blendgate-soft','blendgate-single','blendgate-pledge','score-soft','current-soft']
    launch('aim',['online','queue']+arms,go,int(sys.argv[1]),['aim.py','receiver.py','landmarks.py','scores/lock.json','origin/lock.json'])
