"""Deadline menus with local prefix exchange. Uses the existing V9.4 optimizer and physical dispatcher."""
from functools import lru_cache
from math import ceil,floor
from workload import require
from profile_cost import mixed
from market import Bid

def cover_plan(needed,additional,supplies):
    """Minimal count of 256-token units; use the fewest interchangeable donor prefixes."""
    units=(max(0,needed)+255)//256
    if units==0:return ()
    if units*256>additional:return None
    steps=[]
    for supply,sid,old in sorted(supplies,key=lambda t:(-t[0],t[1])):
        take=min(units,supply)
        if take:
            steps.append((sid,old,take*256))
            units-=take
        if not units:return tuple(steps)
    return None

class Prefix:
    share=False
    calibrated=True
    def __init__(self,*args):
        super().__init__(*args)
        self.proposals={}
        self.supplies={}
        self.predict=lru_cache(90000)(self._predict)
    def _predict(self,n,p):
        return mixed(n,p) if self.calibrated else 1.15*self.g.t_replay(n,p)
    def inputs(self):
        m,w,c=super().inputs()
        self.proposals.clear()
        self.supplies.clear()
        self.true_mem=m
        # At an exactly full pool, the parent would otherwise skip all zero-net swaps.
        # Actual offers are independently limited to true_mem, including zero.
        return (max(1,m)if self.share else m),w,c
    def scenario(self,s):
        ctx,slack,_=self.snapshot(s)
        if s.state=='gen':
            speed=min(self.g.t_dec(b,s.ctx)for b in (1,2))
            ctx=min(self.W['agent_ctx_cap'],ctx+ceil(self.W['tick']/speed))
        step=self.g.t_dec(2,ctx)
        return ctx,slack-step,self.W['slo']*.50-step
    def budgets(self,s,h):
        ctx,a,b=self.scenario(s)
        queue=self.queue(h)
        return ctx,(a-queue,b-queue)
    def transferable(self,s,h):
        # Only a completed, quiescent replica which meets BOTH screening budgets
        # may donate. Stop at the first failing step; do not assume monotonicity.
        if s.sb!=h.id or s.sb_busy or s.sb_len<512 or s.state not in ('gen','think') or s.rec is not None:return 0
        if s.ready is not None or s.host is None or self.H[s.host].leaving:return 0
        if h.sb[s.id]!=s.sb_len+512:return 0
        ctx,bands=self.budgets(s,h)
        threshold=min(bands)
        if threshold<=0 or self.predict(ctx-s.sb_len,s.sb_len)>threshold:return 0
        count=0
        for p in range(s.sb_len-256,255,-256):
            if self.predict(ctx-p,p)>threshold:break
            count+=1
        return count
    def donors(self,h):
        if h.id not in self.supplies:
            v=[]
            for sid in h.sb:
                s=self.S[sid]
                count=self.transferable(s,h)
                if count:v.append((count,s.id,s.sb_len))
            self.supplies[h.id]=v
        return self.supplies[h.id]
    def exchange(self,s,h,size):
        shortage=size-min(self.free(h,False),self.true_mem)
        if shortage<=0:return ()
        if not self.share:return None
        return cover_plan(shortage,size,[z for z in self.donors(h) if z[1]!=s.id])
    def cutpoints(self,s,ctx,bands):
        """First additional prefix for each currently missed scenario."""
        prev=self.predict(ctx-s.sb_len,s.sb_len)
        missing=[b for b in bands if 0<b<prev]
        if not missing:return ()
        best=0;out=[]
        for p in (*range(s.sb_len+256,s.ctx,256),s.ctx):
            t=self.predict(ctx-p,p)
            count=sum(t<=b for b in missing)
            if count>best:
                best=count
                out.append((p,count))
                if best==len(missing):break
        return out
    def candidates(self,s,work,mem,credit):
        if not self.available(s):return []
        new=int(s.sb is None)
        if new and not credit:return []
        hp=self.H[s.host]
        risk=self.cached(hp)
        if risk<=0:return []
        ctx,one,two=self.scenario(s)
        if self.predict(ctx-s.sb_len,s.sb_len)<=min(one,two):return []
        eligible=[]
        for h in (self.live.values()if new else (self.H[s.sb],)):
            if h.id==s.host or h.leaving or not h.present or s.id in h.prim:continue
            if self.site=='synthetic' and hp.gar==h.gar:continue
            if self.free(h,True)<self.bud(s,s.ctx+512):continue
            if h.id not in self.dest_cost:
                self.dest_cost[h.id]=self.backlog(h)+.10*h.ngen+.05*len(h.q)+.15*(1-self.free(h,False)/self.g.cap)+self.risk(h,[300.])
            eligible.append((self.dest_cost[h.id],h.id))
        opts=[];devices=0;menus={};charges={}
        for _,hid in sorted(eligible):
            h=self.H[hid]
            survival=1.-self.cached(h)
            if survival<=0:continue
            found=False
            q=self.queue(h)
            if q not in menus:menus[q]=self.cutpoints(s,ctx,(one-q,two-q))
            for p,count in menus[q]:
                size=p-s.sb_len+512*new
                if p not in charges:charges[p]=self.price(s,p)
                charge=charges[p]
                if charge>work:continue
                change=self.exchange(s,h,size)
                if change is None:continue
                net=size-sum(t[2]for t in change)
                require(0<=net<=self.true_mem and net<=self.free(h,False),'net reservation')
                value=round(1e6*risk*survival*count/2)
                if value<=0:continue
                b=Bid(s.id,h.id,p,ceil(1e6*charge),net,new,value)
                self.proposals[s.id,h.id,p]=change
                opts.append(b)
                found=True
            devices+=int(found)
            if devices==3:break
        return opts
    def hosts(self,s,p):
        # The submitted menu includes the explicitly reserved releases.
        for h in (self.live.values() if s.sb is None else (self.H[s.sb],)):
            if (s.id,h.id,p)in self.proposals:yield h
    def commit(self,s,h,p):
        plan=self.proposals[s.id,h.id,p]
        require(s.host!=h.id and self.free(h,True)>=self.bud(s,s.ctx+512),'promotion space')
        for sid,old,n in plan:
            donor=self.S[sid]
            require(sid!=s.id and donor.sb_len==old and donor.sb==h.id and not donor.sb_busy and
                    self.transferable(donor,h)*256>=n and h.sb[sid]==old+512,'unsafe release')
        for sid,old,n in plan:
            donor=self.S[sid]
            donor.sb_len-=n
            h.sb[sid]-=n
            self.mass-=n
            ctx,bands=self.budgets(donor,h)
            require(self.predict(ctx-donor.sb_len,donor.sb_len)<=min(bands),'donor violation')
            if self.scoring():
                self.c['prefix_donors']+=1
                self.c['returned_tokens']+=n
        if self.scoring() and plan:
            self.c['swaps']+=1
            self.c['swaps_new']+=int(s.sb is None)
        require(self.free(h,False)>=p-s.sb_len+512*int(s.sb is None),'insufficient post-swap space')
        return super().commit(s,h,p)

