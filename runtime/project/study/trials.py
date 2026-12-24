"""One placement implementation, its ablations and matched controls."""
from workload import AgentCapacity,collections,require,d,schedules
from robust import Monitored
import factor
def top(values,k):
    # Each possible common origin outage defines one alternative scenario.
    # Charging the same free slot twice inside a scenario is forbidden.
    return sum(sum(sorted(x,reverse=True)[:k])for x in values.values())
def loss(t,b):
    if b<=0:return 1.
    return min(1.,max(0.,2*t/b-1.))

class Opportunity:
    def queue(self,h):
        return self.backlog(h)+(max(0.,h.busy_until-self.now) if h.run is not None and h.run.kind=="sb" else 0.)
    def value_lost(self,h,need,queue):
        if not h.sb:return 0.
        free=self.free(h,True)
        old=free//need
        new=(free-need)//need
        if old<=0:return 0.
        # Simulate the engine's smallest-reservation eviction rule on a local copy.
        evicted=set()
        room=self.free(h,False)
        for sid in sorted(h.sb,key=h.sb.get):
            if room>=need:break
            evicted.add(sid)
            room+=h.sb[sid]
        before=collections.defaultdict(list)
        after=collections.defaultdict(list)
        for sid in h.sb:
            s=self.S[sid]
            if s.host is None or not s.sb_len or s.state not in ("gen","think"):continue
            src=self.H[s.host]
            if src.leaving or not src.present:continue
            domain=src.gar if self.site=="synthetic" else src.id
            if self.site=="synthetic" and h.gar==domain:continue
            projected=s.ctx
            slack=self.W["slo"]
            if s.state=="gen":
                r=self.calls[self.index[s.id,s.k]]
                slack-=r[2]+r[4]
                projected+=int(max(0.,self.now-s.gen_start)/self.g.t_dec(1,s.ctx))
            projected=min(projected,self.W['agent_ctx_cap'])
            slack-=self.g.t_dec(h.ngen+1,projected)
            if slack<=0:continue
            # Common cold/warm queue is a marginal comparison, not a service guarantee.
            penalty=lambda p:loss(queue+(1+self.W["beta_pre"])*self.g.t_replay(projected-p,p),slack)
            delta=penalty(0)-penalty(s.sb_len)
            if delta<=0:continue
            life=self.resid_life_samples(s)
            gain=self.match(src,life,0.)*(1.-self.match(h,life,0.))*delta
            before[domain].append(gain)
            if sid not in evicted:after[domain].append(gain)
        return max(0.,top(before,old)-top(after,new))
    def pick_host(self,s,need,exclude=(),mode=None):
        if mode not in ('joint','guard'):
            return super().pick_host(s,need,exclude,mode)
        self.places+=1
        require(need==self.W['agent_ctx_cap']+512,'fixed-size slot')
        life=self.resid_life_samples(s)
        x=s.calls[0][0]
        remaining=self.W["slo"]-(self.now-s.t0)
        options=[]
        for h in self.live.values():
            if not h.present or h.leaving or h.id in exclude or s.id in h.sb or self.free(h,True)<need:continue
            queue=self.queue(h)
            foreground=queue+self.g.t_replay(x)*(1+self.W["beta_pre"]*(h.ngen>0))
            burden=self.backlog(h)+self.W["kappa"]*(1-self.free(h,True)/self.g.cap)
            immediate=loss(foreground,remaining)
            risk=self.match(h,life,0.)
            price=self.value_lost(h,need,queue) if mode=="joint" else 0.
            options.append((immediate,risk+.008*burden,price,h))
        if not options:return None
        # Lexicographic foreground guard, then additive expected loss surrogate.
        guard=min(options,key=lambda z:(z[0],z[1]))
        win=min(options,key=lambda z:(z[0],z[1]+z[2]))
        risk=min(options,key=lambda z:z[1])
        if self.scoring():
            self.c["admits"]+=1
            self.c["guard_redirect"]+=int(guard[-1].id!=risk[-1].id)
            self.c["slot_redirect"]+=int(win[-1].id!=guard[-1].id)
            self.c["price_positive"]+=int(guard[2]>0)
            self.c["priced_options"]+=sum(z[2]>0 for z in options)
        return win[-1]

class Frugal:
    # V5 priority.py + frugal.linear, for 8B only. 125ms flush, retry every 30s.
    def __init__(self,*args):
        super().__init__(*args)
        self.pending_ids={}
    def eligible(self,s):
        return s.host is not None and s.ctx>=256 and not self.H[s.host].leaving and not self.admit_q and self.g.t_replay(s.ctx)>=.60*self.W['slo']
    def insure(self,s):
        if s.sb is not None:return super().insure(s)
        if not self.eligible(s):return
        if not self.pending_ids:self.push(self.now+.125*self.W["slo"],'offer',0)
        self.pending_ids[s.id]=(s.host,s.epoch)
    def on_offer(self,a,b):
        q,self.pending_ids=self.pending_ids,{}
        active=[s for sid,stamp in q.items() if (s:=self.active.get(sid)) is not None and
            s.sb is None and (s.host,s.epoch)==stamp and self.eligible(s)]
        for s in sorted(active,key=lambda s:(s.ctx,s.id)):
            if not self.credit_available():break
            h=len(self.live)
            bucket=int((self.now-self.W["t_start"])//30)
            u=min(1.,max(self.mass/max(1,h*self.P['limit']*self.g.cap),self.budget_use.get(bucket,0)/max(.00001,self.W["work_frac"]*30*h)))
            x=min(1.,self.risk(self.H[s.host],[300.])/.10)
            cost=self.g.t_replay(s.ctx)/self.W["slo"]
            if .60+.20*u*(1-x)<=cost and cost*u<=.80+.55*x:super().insure(s)
            else:self.c['pressure_skip']+=1
def retry(sim):
    if sim.admit_q:return
    for s in sim.active.values():
        if s.sb is None:sim.insure(s)

class Audit:
    def session_lost(self,s,h):
        if self.scoring():
            spent=0.
            if s.state=='gen':
                call=self.calls[self.index[s.id,s.k]]
                spent=call[2]+call[4]
            if s.state=='queued':spent=self.now-s.call_t
            self.c['state_'+s.state]+=1
            self.c['already_late']+=int(spent>self.W['slo'])
        return super().session_lost(s,h)
    def summary(self,*args):
        result=super().summary(*args)
        return result

def factory(E,arm,job,w):
    if arm in ('load_full','risk_full','load_need','risk_need'):
        Parent,pol,first=factor.factory(E,arm,job,w)
    elif arm=='timer':
        Parent,pol=d.old_timer(E)
        first="match"
    elif arm=='frugal':
        class Parent(Frugal,AgentCapacity,E.Sim):pass
        w["tick"]=30
        pol=dict(E.POLICIES['Cover'],name="frugal",on_tick=retry,trim=False)
        first="match"
    else:
        assert arm in ("risk","load","joint","guard","joint_greedy","future")
        class Parent(Opportunity,Monitored,AgentCapacity,E.Sim):
            variant={"joint_greedy":"greedy_","future":"dp_"}.get(arm,"")+"switch_cut_band"
        pol=E.P(arm,"least","eager","eager","edf","none",True)
        pol.update(trim=True,on_tick=lambda sim:sim.optimise())
        first={"risk":"match","load":"least","guard":"guard"}.get(arm,"joint")
    class Checked(Audit,Parent):pass
    return Checked,pol,first

def design(name):
    assert name=="compare"
    grid=[(a,m,12) for a in ['risk_full','risk_need','load_full','load_need'] for m in range(0,31,5)]
    grid += [(a,20,12) for a in ['risk','load','joint','guard','joint_greedy','future','timer','frugal']]
    return dict(name=name,files=["workload.py","observe.py","execute.py","factor.py","trials.py"],
        grid=grid,jobs=schedules('validation'),
        scope="Separate from factor. 8B, fixed 1024, validation task bank, caution prior project reuse. No cloud.",
        analysis="Primary trace, 20% memory and 12% charged work. D10 paired by schedule, A10 guard and H. Joint vs risk, load, guard (isolate opportunity), timer, Frugal, joint_greedy; future ablation. Report all. No gain claim without both D improvement and A guard vs strong controls. Replicate 7-point memory panel. Separate synthetic regular/shift and group size. Resample 10000 paired schedules stratified by site or shock size. No threshold prediction fitted: development does not support a stable crossover.")

