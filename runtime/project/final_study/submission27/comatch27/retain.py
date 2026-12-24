"""Counterfactual residual recovery mass for primary placement and prefix retention."""
from epochs import *
from epochs import DEPS as INPUTS
DEPS=INPUTS+['epochs.py']
def optimize(parent,mode):
    class Shadow(parent):
        def envelope(self,h,i,room):
            # Return ready probability, minimum physical occupancy, deadline surplus.
            s=self.S[i]
            if s.host not in self.live or s.state!='gen' or i not in self.steps or i not in self.since or s.sb_len<=0:return 0.,0
            claim=self.since[i]+TURN+EXTRA
            if room<claim:return 0.,0
            k=math.floor((self.admission_slack(s)-max(self.delays)-self.queue(h))/.02)
            if k<3:return 0.,0
            cur=s.ctx+max(0,int((self.now-s.gen_start)/self.steps[i]))
            if limit(s.sb_len,s.ctx,k)<cur:return 0.,0
            lo,hi=0,s.sb_len//128
            while lo<hi:
                m=(lo+hi)//2
                if limit(m*128,s.ctx,k)<cur:lo=m+1
                else:hi=m
            p=max(128,lo*128)
            if p>s.sb_len or limit(p,s.ctx,k)<cur:p=s.sb_len
            return self.p(self.H[s.host]),p+EXTRA
        def prefix_portfolio(self,h,room):
            # Multiple-choice knapsack over {evict, sufficient aligned prefix, intact}.
            # Dominance by the same byte count, then by all smaller states.
            front={0:((0.,0),())}
            for i,n in h.sb.items():
                s=self.S[i];mass,tiny=self.envelope(h,i,room)
                menu=[(0,0.),(n,mass)]
                if tiny and tiny<n and not s.sb_busy and s.sb_len+EXTRA==n:
                    menu.append((tiny,mass))
                out={}
                for used,(v,act) in front.items():
                    for size,gain in menu:
                        w=used+size
                        if w>room:continue
                        val=v[0]+gain,v[1]+max(0,size-EXTRA)
                        if w not in out or val>out[w][0]:out[w]=val,act+(size,)
                front={};best=(-1.,0)
                for w in sorted(out):
                    if out[w][0]>best:front[w]=out[w];best=out[w][0]
            return max(front.values())
        def evict_sb(self,h,need):
            if mode=='price' or self.free(h,False)>=need or self.pending_retention is not None:return super().evict_sb(h,need)
            room=self.g.cap-sum(h.prim.values())-need
            if room<0:return super().evict_sb(h,need)
            self.seal['refit']+=1
            val,plan=self.prefix_portfolio(h,room)
            for (i,n),keep in zip(list(h.sb.items()),plan):
                s=self.S[i]
                assert s.sb==h.id and n>=keep
                if not keep:self.drop_sb(s);self.evictions+=1
                elif keep<n:
                    assert not s.sb_busy and s.sb_len+EXTRA==n and (keep-EXTRA)%128==0
                    self.mass-=n-keep;h.sb[i]=keep;s.sb_len=keep-EXTRA
                    self.seal['trim']+=1
            assert self.free(h,False)>=need
            return super().evict_sb(h,need)
        def choose_live(self,s,exclude,stay):
            if mode=='keep':return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];claim=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,claim):continue
                lag=self.queue(h)+(concurrent(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                room=26000-sum(h.prim.values())+h.prim.get(s.id,0)
                harm=0.
                if h.sb and n:
                    prior=sum(self.envelope(h,i,room)[0]for i in h.sb)
                    if prior: harm=max(0.,prior-self.prefix_portfolio(h,room-claim)[0][0])
                options.append(((lag>dt,n,self.p(h)+harm,lag,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1] if options else None
    return Shadow
def build(j,a,pred):
    base,mode=a.split('_')
    assert base in ('fixed','hazard','ahead')and mode in ('price','keep','joint')
    cls=make_live(j,'hazard',pred)
    if base!='hazard':cls=duration(cls,base)
    return optimize(cls,mode)
