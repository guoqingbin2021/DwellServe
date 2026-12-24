"""Joint new-primary choice and preservation of already resident recoverable prefixes.
No observed future input. New arrivals use the first accepted input length only.
Only the standard engine creates/executes jobs and consumes stream credits.
"""
import decision_fork as d
from collections import defaultdict
from trials import loss
from profile_cost import mixed,factor
from time import perf_counter_ns
import numpy as np

# item=(failure domain, session, integer risk score, reservation sizes).
# The positive menu entries retain the same estimated timely slot. Zero drops it.
def solve(items,capacity,k,greedy=False):
    assert capacity>=0 and k>=0
    order=sorted(items,key=lambda r:(r[0],-r[2],r[1]))
    if greedy:
        order=sorted(order,key=lambda r:(-r[2]/min(r[3]),r[1]))
        room=capacity;kept={}
        for g,i,v,opts in order:
            n=min(opts)
            if n<=room:
                kept[i]=n;room-=n
        for g,i,v,opts in order:
            if i in kept and max(opts)-kept[i]<=room:
                room-=max(opts)-kept[i];kept[i]=max(opts)
        return score_full([t for t in items if t[1] in kept],k),kept
    # Sparse exact DP. Processing a domain in nonincreasing order of score
    # lets us count the best k promotions with a capped cardinality state.
    state={(0,0):(0,())};prev=None
    for g,i,v,opts in order:
        new={}
        for (used,c),(score,path) in state.items():
            if prev!=g:c=0
            for n in (0,*opts):
                if used+n>capacity:continue
                key=used+n,min(k,c+int(n>0))
                value=score+(v if n and c<k else 0),path+(n,)
                if key not in new or new[key]<value:new[key]=value
        state=new;prev=g
    best=max((score,n,path) for (n,c),(score,path) in state.items())
    return best[0],{row[1]:a for row,a in zip(order,best[-1]) if a}

def score_full(items,k):
    groups=defaultdict(list)
    for g,i,v,opts in items:groups[g].append(v)
    return sum(sum(sorted(vals,reverse=True)[:k]) for vals in groups.values())

class Joint(d.Repair):
    route_mode='base'
    placement_policy='joint'
    menu='flex'
    simple=False
    exact=True
    def attach_group(self):
        super().attach_group()
        self.pending_retention=None;self.micros=[]
    def retained_depth(self,s,h):
        # A local, conditional proxy. Restore only at original input boundaries.
        old=s.sb_len
        if not old or s.state not in ('gen','think') or old>s.ctx or s.host not in self.live:return None
        slack=self.W['slo']-self.queue(h)-max(self.delays)
        if s.state=='gen':
            slack-=self.W['slo']-self.admission_slack(s)
            log=self.books.get(s.id)
            n=log.count(self.now)-log.length if log else max(1,int((self.now-s.gen_start)/max(1.e-8,self.steps.get(s.id,self.rate))))
            slack-=max(1,n)*self.rate*(factor(1,s.ctx) if h.ngen else 1.)
        if slack<=0:return None
        lo=s.ctx
        for at,n,serial in reversed(list(self.edges(s,0,s.ctx))):
            t=n*self.rate*(factor(1,at)if h.ngen else 1.) if serial else (mixed(n,at) if h.ngen else self.g.t_pre(n,at))
            if t>slack:
                if serial:lo-=min(n,int(slack/(t/n)))
                break
            slack-=t;lo=at
        if lo>old:return None
        # An absent log and an existing log with a short committed prompt are not equivalent.
        if not lo and s.state=='think':return None
        # Choose no artificial new chunk boundary when the entire input is cheap.
        return lo or old
    def options(self,h):
        items=[]
        for sid,n in h.sb.items():
            s=self.S[sid];a=self.H[s.host] if s.host in self.live else None
            domain=(a.gar if self.site=='synthetic' else a.id) if a else -1
            p=self.retained_depth(s,h) if a else None
            opts=(n,);weight=0
            if p is not None and a is not None and not a.leaving:
                life=self.resid_life_samples(s)
                weight=round(1.e9*self.match(a,life,0.)*(1.-self.match(h,life,0.)))
                if self.menu=='flex' and not s.sb_busy and n==s.sb_len+512 and 0<p<s.sb_len:opts=(p+512,n)
            items.append((domain,sid,weight,opts))
        return items
    def price_plan(self,h,need):
        if not h.sb:return 0.,{}
        free=self.free(h,True);room=free-need
        slots=room//need
        items=self.options(h)
        original=score_full(items,free//need)
        if self.free(h,False)>=need:return (original-score_full(items,slots))*1.e-9,dict(h.sb)
        if not slots or self.simple:
            kept=dict(h.sb)
            for sid in sorted(h.sb,key=h.sb.get):
                if sum(kept.values())<=room:break
                kept.pop(sid)
            score=score_full([item for item in items if item[1] in kept],slots)
        else:
            score,kept=solve(items,room,slots,not self.exact)
        assert score<=original and sum(kept.values())<=room
        return (original-score)*1.e-9,kept
    def initial(self,s,need,exclude):
        self.pending_retention=None
        if self.placement_policy=='original':return super().initial(s,need,exclude)
        if self.placement_policy in ('load','risk'):
            self.location=self.placement_policy
            return super().initial(s,need,exclude)
        assert need==self.W['agent_ctx_cap']+512 and self.admitting==s.id
        opts=[h for h in self.live.values() if h.id not in exclude and h.present and not h.leaving and s.id not in h.sb and self.free(h,True)>=need]
        if not opts:return None
        self.places+=1
        low=min(len(h.prim)for h in opts)
        life=self.resid_life_samples(s);slack=self.W['slo']-(self.now-s.t0)
        x=s.calls[0][0]
        plans=[]
        for h in opts:
            if len(h.prim)>low:continue
            q=self.queue(h)
            now=loss(q+self.g.t_replay(x)*(1+self.W['beta_pre']*(h.ngen>0)),slack)
            burden=self.backlog(h)+self.W['kappa']*(1-self.free(h,True)/self.g.cap)
            fore=self.match(h,life,0.)+.008*burden
            delta,kept=self.price_plan(h,need)
            price=delta if self.placement_policy=='joint' else 0.
            plans.append(((now,fore+price),h,kept,fore,delta))
        value,h,kept,risk,delta=min(plans,key=lambda t:t[0])
        other=min(plans,key=lambda t:(t[0][0],t[3]))
        if self.scoring():
            self.c['redirections']+=int(h.id!=other[1].id)
            self.c['cohost']+=int(bool(h.prim))
            self.c['price_active']+=sum(t[4]>0. for t in plans)
            self.c['admits']+=1
        assert value<=other[0]
        if self.free(h,False)<need:self.pending_retention=(h.id,need,kept)
        return h
    def evict_sb(self,h,need):
        plan=self.pending_retention
        if plan is None:return super().evict_sb(h,need)
        self.pending_retention=None
        assert h.id==plan[0] and need==plan[1] and self.admitting is not None
        kept=plan[2]
        for sid,n in list(h.sb.items()):
            s=self.S[sid]
            if sid not in kept:
                self.drop_sb(s);self.evictions+=1
            elif kept[sid]<n:
                assert not s.sb_busy and n==s.sb_len+512 and kept[sid]>512
                p=kept[sid]-512
                assert self.retained_depth(s,h)==p
                self.mass-=n-kept[sid];h.sb[sid]=kept[sid];s.sb_len=p
                if self.scoring():
                    self.c['trimmed']+=1;self.c['positions_freed']+=n-kept[sid]
        assert self.free(h,False)>=need
        return super().evict_sb(h,need)
    def summary(self,*a):
        r=super().summary(*a)
        assert self.pending_retention is None
        for key in ('redirections','price_active','trimmed','positions_freed','admits','cohost'):r[key]=self.c[key]
        return r


