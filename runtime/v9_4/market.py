"""Finite-horizon stochastic knapsack and assignment of viable replay prefixes."""
import math
from collections import defaultdict
from time import perf_counter_ns
from dataclasses import dataclass
import numpy as np
from scheduler import require
from impulse import Impulse
from design import Survival
from frontier import exact,audit
from integer import lift
from compress import compressed

@dataclass(frozen=True)
class Bid:
    sid:int
    dest:int
    end:int
    work:int
    mem:int
    new:int
    value:int


def continuation(offers,B,H):
    """iid arrival per slot, integer work units, idle offer (0,0).
    The block limit is fixed for this forecast only, checked separately at dispatch.
    """
    require(H>=0 and B>=0 and offers,"table shape")
    V=np.zeros((H+1,B+1))
    from collections import Counter
    demand=Counter(offers)
    for n in range(1,H+1):
        prev=V[n-1]
        V[n]=prev
        for (w,z),count in demand.items():
            if 0<w<=B:
                V[n,w:]+=np.maximum(0,z+prev[:-w]-prev[w:])*count/len(offers)
        require(np.all(np.diff(V[n])>=-1e-6),"invalid monotonicity")
        V[n]=np.maximum.accumulate(V[n])
    return V


def select(groups,resources,future,scale,limit=24000):
    """At most one bid per session and per destination. Exact within submitted menus.
    Search limit preserves a feasible incumbent and an additive upper bound.
    """
    W,M,C=resources
    require(min(W,M,C)>=0 and scale>0,"capacity")
    def tail(w):
        return float(future[min(len(future)-1,(W-w)//scale)])
    group_ids=set()
    clean=[]
    for group in groups:
        if not group:continue
        sid=group[0].sid
        require(sid not in group_ids,"repeated session")
        group_ids.add(sid)
        row=[]
        for b in group:
            require(b.sid==sid and b.work>0 and b.mem>=0 and b.new in (0,1) and b.value>=0,"bid")
            if b.work<=W and b.mem<=M and b.new<=C and b.value>0:row.append(b)
        if row:clean.append(sorted(row,key=lambda b:(-b.value,b.work,b.dest)))
    clean.sort(key=lambda q:-q[0].value)
    total=sum(row[0].value for row in clean)
    require(all(x<=y for x,y in zip(future,future[1:])),"nonmonotone value")
    best=(tail(0),0,0)
    winner=()
    stack=[(0,0,0,0,0,0,total,())]
    visited={}
    def optimistic(i,w,m,c,used):
        # Discard individually impossible bids. Remaining relaxations separately
        # enforce one per job and one per device, then fractional work and memory.
        # For each job allow its highest profit at its lowest (possibly
        # inconsistent) resource use. This only enlarges the feasible set.
        minima=[]
        dest={}
        for row in clean[i:]:
            viable=[b for b in row if w+b.work<=W and m+b.mem<=M and c+b.new<=C and not used&(1<<b.dest)]
            if not viable:continue
            for b in viable:dest[b.dest]=max(dest.get(b.dest,0),b.value)
            minima.append((viable[0].value,min(b.work for b in viable),min(b.mem for b in viable)))
        def relaxed(k,capacity):
            # Any nonnegative dual price works. Construct it at a greedy break.
            left=capacity
            for v in sorted(minima,key=lambda t:t[0]/max(1,t[k]),reverse=True):
                if v[k]>left:
                    a,d=v[0],v[k]
                    return (a*capacity+sum(max(0,d*x[0]-a*x[k]) for x in minima))//d
                left-=v[k]
            return sum(x[0] for x in minima)
        return min(sum(dest.values()),relaxed(1,W-w),relaxed(2,M-m))
    count=0
    while stack and count<limit:
        i,w,m,c,used,z,left,path=stack.pop()
        count+=1
        current=(z+tail(w),-w,-m)
        if current>best:
            best=current
            winner=path
        if i==len(clean) or current[0]+left<best[0]:continue
        key=(i,w,m,c,used)
        if visited.get(key,-1)>=z:continue
        visited[key]=z
        if len(clean)>=4:
            cap=optimistic(i,w,m,c,used)
            if (current[0]+cap,-w,-m)<=best:continue
        row=clean[i]
        nxt=left-row[0].value
        stack.append((i+1,w,m,c,used,z,nxt,path))
        for b in reversed(row):
            if used&(1<<b.dest) or w+b.work>W or m+b.mem>M or c+b.new>C:continue
            stack.append((i+1,w+b.work,m+b.mem,c+b.new,used|(1<<b.dest),z+b.value,nxt,path+(b,)))
    upper=max([best[0]]+[z+optimistic(i,w,m,c,used)+tail(w) for i,w,m,c,used,z,left,_ in stack])
    return winner,best[0],upper,count


def density(groups,cap):
    selected=[]
    used=set()
    occupied=set()
    W,M,C=cap
    for b in sorted((b for row in groups for b in row if b.value>0),
                     key=lambda b:(-b.value/b.work,b.work,b.sid,b.dest,b.end)):
        if b.dest in occupied or b.sid in used or b.work>W or b.mem>M or b.new>C:continue
        selected.append(b)
        occupied.add(b.dest)
        used.add(b.sid)
        W-=b.work
        M-=b.mem
        C-=b.new
    return tuple(selected)


class Market(Impulse):
    def __init__(self,*args):
        super().__init__(*args)
        self.last={}
        self.history_offers=[]
        self.events=[]
        self.table=None
        self.escrow=0
        self.period=-1
        self.forecasts={}
        self.dest_cost={}

    def forecast(self,h,t):
        return Survival.prob(self,h,[t])

    def cached(self,h):
        if h.id not in self.forecasts:
            self.forecasts[h.id]=self.forecast(h,30)
        return self.forecasts[h.id]

    def candidates(self,s,work,mem,credit):
        if not self.available(s):return []
        new=int(s.sb is None)
        if new and not credit:return []
        hp=self.H[s.host]
        risk=self.cached(hp)
        if risk<=0:return []
        slack=self.W["slo"]
        projected=s.ctx
        if s.state=="gen":
            r=self.calls[self.index[s.id,s.k]]
            slack=max(0.,slack-r[2]-r[4])
            projected+=int(max(0.,self.now-s.gen_start)/self.g.t_dec(1,s.ctx))
        old=self.g.t_replay(projected-s.sb_len,s.sb_len)
        if "reach" in self.variant:
            # Stress the recovery cost at the next review. The terms model
            # additional decoded tokens or one future 256-token call.
            extra=math.ceil(self.W["tick"]/self.g.t_dec(1,s.ctx)) if s.state=="gen" else 256
            horizon=min(self.W["agent_ctx_cap"],projected+extra)
            if (1+self.W["beta_pre"])*self.g.t_replay(horizon-s.sb_len,s.sb_len)<=slack:
                return []
        elif old<=slack*.60:return []
        if "expiry" in self.variant and s.state=="think" and s.ctx>self.W["agent_ctx_cap"]*3//4:
            return []
        opts=[]
        p=s.ctx
        targets={p}
        if "cut" in self.variant:
            # A cheaper short option, satisfying the same residual-time target
            # on the current visible log and conservatively projected tail.
            for k in range(s.sb_len+256,s.ctx,256):
                if self.g.t_replay(projected-k,k)*1.15<=.50*slack:
                    targets.add(k)
                    break
        if "lean" in self.variant or "middle" in self.variant:
            # Intermediate service offer when the strongest guarantee would not fit.
            for k in range(s.sb_len+256,s.ctx,256):
                if self.g.t_replay(projected-k,k)*1.15<=.80*slack:
                    targets.add(k)
                    break
        for p in sorted(targets):
            size=p-s.sb_len+512*new
            charge=self.price(s,p)
            if size>mem or charge>work:continue
            hosts=[]
            for h in self.hosts(s,p):
                if h.id not in self.dest_cost:
                    cost=self.backlog(h)+.10*h.ngen+.05*len(h.q)+.15*(1-self.free(h,False)/self.g.cap)
                    self.dest_cost[h.id]=(cost,self.risk(h,[300.]))
                cost,marginal=self.dest_cost[h.id]
                collision=self.site=="synthetic" and hp.gar==h.gar
                if collision:continue
                r=self.cached(h)
                hosts.append((cost+marginal,h.id,r,cost))
            for _,hid,r,cost in sorted(hosts)[:3]:
                # Parameter-free uniform slack CDF conditional on observed deadline.
                # Marginal probability surrogate, not a whole-system guarantee.
                remain=self.g.t_replay(projected-p,p)
                gain=min(1.,old/max(.001,slack))-min(1.,remain/max(.001,slack))
                if "band" in self.variant:
                    den=max(.001,slack)
                    def loss(t):
                        return min(1.,max(0.,(t/den-.80)/.20 if "lean" in self.variant else 2*t/den-1))
                    gain=loss(old*1.15)-loss(remain*1.15)
                if "now" in self.variant:gain=1
                if "near" in self.variant:
                    weight=self.forecast(hp,10)
                else:weight=risk
                u=max(0.,weight*(1-r)*gain)
                if cost+charge>30:continue
                opts.append(Bid(s.id,hid,p,math.ceil(charge*1e6),size,new,round(1e6*u)))
        return opts

    def optimise(self):
        mem,work,credit=self.inputs()
        width=100000
        cols=math.ceil(self.W["work_frac"]*30*len(self.live)*1e6/width)
        tick=int(self.now-self.W["t_start"])
        if self.admit_q or not mem or not work:return
        groups=[]
        self.dest_cost.clear()
        self.forecasts.clear()
        for s in sorted(self.active.values(),key=lambda s:s.id):
            group=self.candidates(s,work,mem,credit)
            if group:groups.append(group)
        self.c["ticks_with_room"]+=1
        if not groups:return
        self.c["positive_sessions"]+=sum(any(b.value for b in row) for row in groups)
        self.c["multi_positive"]+=int(sum(any(b.value for b in row) for row in groups)>1)
        if "dp" in self.variant:
            if not self.table or self.table[0]!=(tick//30,cols):
                # Estimate an arrival law from the last 120 observed seconds.
                recent=[(w,v) for t,w,v in self.history_offers if tick-t<=120]
                choices=recent+[(0,0)]*max(0,120-len(recent))
                self.table=((tick//30,cols),continuation(choices,cols,29))
            future=np.rint(self.table[1][29-tick%30]).astype(np.int64)
            for group in groups:
                top=max(group,key=lambda b:b.value)
                if self.last.get(top.sid)!=(top.end,top.new):
                    self.last[top.sid]=(top.end,top.new)
                    self.history_offers.append((tick,math.ceil(top.work/width),top.value))
        else:future=(0,)
        cap=(math.floor(work*1e6),mem,credit)
        if tick//30!=self.period:
            self.period=tick//30
            self.escrow=0
        simple=density(groups,cap)
        if "match" in self.variant:
            self.escrow+=sum(b.work for b in simple)
            cap=(min(cap[0],self.escrow),mem,credit)
        safe=audit(simple,groups,cap,future,width)
        if "greedy" in self.variant:
            solution=simple
            lo=hi=safe[0]
            n=0
            self.c["greedy"]+=1
        if "greedy" not in self.variant:
            fast,visited,how=compressed(groups,cap,future,width)
            self.c["reduced_"+how]+=1
            self.c["reduced_work"]+=visited
            if fast is not None:
                solution,key=fast
                n=0
                lo=hi=key[0]
            else:
                solution,lo,hi,n=select(groups,cap,future,width,limit=400 if len(groups)<9 else 40)
                if hi>lo:
                    opt,steps=exact(groups,cap,future,width,limit=6000 if len(groups)>8 else 15000)
                    if opt is None:
                        self.c["milp"]+=1
                        opt=lift(groups,cap,future,width)
                        self.c["timeout"]+=int(opt is None)
                    self.c["rescue"]+=1
                    self.c["rescue_work"]+=steps
                    if opt is not None:
                        path,key=opt
                        require(lo<=key[0]<=hi,"inconsistent bounds")
                        if key>audit(solution,groups,cap,future,width):
                            solution=path
                        lo=hi=key[0]
        if "greedy" not in self.variant:
            chosen=audit(solution,groups,cap,future,width)
            require(chosen[0]==lo and hi>=safe[0],"score mismatch")
            require(hi>lo or chosen[0]>=safe[0],"incorrect optimality label")
            # Keep a simple action on an exact tie. Prefer lower work/memory
            # on a primary tie. Never take an unresolved incumbent below density.
            if chosen<=safe:
                solution=simple
                lo=safe[0]
            key=audit(solution,groups,cap,future,width)
            require(key>=safe and hi>=key[0],"invalid proposal")
            self.c["strict_improvement"]+=int(key[0]>safe[0])
            self.c["strict_active"]+=int(key[0]>safe[0] and self.W["m0"]<=self.now<self.W["m1"])
            self.c["menu_active"]+=int(self.W["m0"]<=self.now<self.W["m1"] and any(b.value for row in groups for b in row))
            self.c["resource_tie_gain"]+=int(key>safe and key[0]==safe[0])
            self.c["value_margin"]+=int(key[0]-safe[0])
            self.c["extra_compute"]+=int(key[1]<safe[1])
            self.c["saved_compute"]+=int(key[1]>safe[1])
        # Canonical dispatch order does not depend on the solver's label order.
        solution=sorted(solution,key=lambda b:(b.sid,b.dest,b.end))
        self.c["choice_ticks"]+=1
        self.c["multi_issued"]+=int(len(solution)>1)
        self.c["nontrivial"]+=int(len(groups)>1)
        self.c["frontier"]+=n
        self.c["gap"]+=int(hi>lo)
        self.c["max_gap"]=max(self.c["max_gap"],round(hi-lo,6))
        self.c["wait"]+=int(not solution)
        self.c["shortened"]+=sum(b.end<self.S[b.sid].ctx for b in solution)
        if "match" in self.variant:
            self.escrow-=sum(b.work for b in solution)
            require(self.escrow>=0,"reference spending")
        mass0=self.mass
        bucket=int((self.now-self.W["t_start"])//30)
        paid=self.budget_use.get(bucket,0.)
        prior=self.created
        for b in solution:
            s=self.S[b.sid]
            require(b.dest in [h.id for h in self.hosts(s,b.end)],"stale host")
            require(self.commit(s,self.H[b.dest],b.end),"budget drift")
        require(self.mass-mass0==sum(b.mem for b in solution) and
                self.created-prior==sum(b.new for b in solution) and
                self.budget_use.get(bucket,0.)-paid<=sum(b.work for b in solution)/1e6+1e-9,
                "actual debit disagrees")



