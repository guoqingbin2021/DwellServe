"""State and resource accounting used for impulse control ablations."""
import math
from design import Survival
from scheduler import require


class Impulse:
    def insure(self,s):
        pass

    def sync_sb(self,s):
        # A new log event must be priced before any extension, including one
        # that arrived while an earlier chunk was running.
        if getattr(self,"authorized",None)==s.id:
            return super().sync_sb(s)

    def protect(self,s):
        require(self.authorized==s.id,"unbooked")
        return self.want

    def commit(self,s,h,p):
        if s.sb is None:
            require(s.sb_len==0 and s.id not in h.sb,"stale destination")
            s.sb=h.id
        require(s.sb==h.id and not s.sb_busy and 0<=s.sb_len<p<=s.ctx and
                h.present and not h.leaving and s.host!=h.id and s.id not in h.prim,"bad plan")
        self.authorized=s.id
        self.want=p
        try:self.sync_sb(s)
        finally:self.authorized=None
        if s.sb_busy:
            self.c["issued"]+=1
        else:self.c["rejected"]+=1
        return s.sb_busy

    def shrink(self):
        limit=self.P["limit"]*len(self.live)*self.g.cap
        if self.mass>limit:
            for _,sid in sorted((n,k) for v in self.live.values() for k,n in v.sb.items()):
                self.drop_sb(self.S[sid])
                self.evictions+=1
                if self.mass<=limit:break
        require(0<=self.mass<=limit,"pool cap")
        return int(limit-self.mass)

    def inputs(self):
        self.credit_available()
        b=int((self.now-self.W["t_start"])//30)
        work=30*self.W["work_frac"]*len(self.live)-self.budget_use.get(b,0.)
        return self.shrink(),max(0.,work),int(self.credit)

    def price(self,s,p):
        if hasattr(self,"charge"):return self.charge(s,p)
        block=self.W["sb_chunk"]
        return sum(self.g.t_pre(min(block,p-k),k) for k in range(s.sb_len,p,block))*(1+self.W["beta_pre"])

    def available(self,s):
        if s.host is None or s.host not in self.live or self.H[s.host].leaving or s.sb_busy:
            return False
        return s.state in ("gen","think") and s.ctx>s.sb_len and s.rec is None and s.ready is None

    def risk30(self,h):
        return Survival.prob(self,h,[30.])

    def target(self,s):
        # Only timestamps of already served calls and the committed input are used.
        v=self.variant.split("_")
        deadline=self.W["slo"]
        x=s.ctx
        if "state" in v and s.state=="gen":
            call=self.calls[self.index[s.id,s.k]]
            deadline=max(0.,deadline-call[2]-call[4])
            x+=int(max(0.,self.now-s.gen_start)/max(.0001,self.g.t_dec(1,s.ctx)))
        suffix=self.g.t_replay(x-s.sb_len,s.sb_len)
        band=.60 if "wide" not in v else .85
        if suffix<=band*deadline:return 0
        if "risk" in v and self.risk30(self.H[s.host])<=0:return 0
        return s.ctx

    def hosts(self,s,p):
        hp=self.H[s.host]
        need=self.bud(s,s.ctx+512)
        for h in ([self.H[s.sb]] if s.sb is not None else self.live.values()):
            if h.id==s.host or h.leaving or s.id in h.prim or not h.present:continue
            if self.free(h,True)<need or self.free(h,False)+h.sb.get(s.id,0)<p+512:continue
            yield h

    def optimise(self):
        mem,work,starts=self.inputs()
        if self.admit_q or not work or not mem:return
        active=sorted((s for s in self.active.values() if self.available(s)),
            key=lambda s:(s.ctx-s.sb_len if "delta" in self.variant else s.ctx,s.id))
        for s in active:
            if s.sb is None and not starts:continue
            p=self.target(s)
            if p<=s.sb_len:continue
            size=p-s.sb_len+512*(s.sb is None)
            if size>mem:continue
            t=self.price(s,p)
            if t>work:continue
            src=self.H[s.host]
            def value(h):
                if "survive" in self.variant:
                    return (h.gar==src.gar,self.risk30(h)+self.backlog(h)+.10*h.ngen+.05*len(h.q)+.15*(1-self.free(h,False)/self.g.cap),h.id)
                return (self.risk(h,[300.])+self.backlog(h)+.10*h.ngen+.05*len(h.q)+.15*(1-self.free(h,False)/self.g.cap)+.1*(h.gar==src.gar),h.id)
            h=min(self.hosts(s,p),key=value,default=None)
            if h is None:continue
            fresh=s.sb is None
            if self.commit(s,h,p):
                work-=t
                mem-=size
                starts-=fresh


