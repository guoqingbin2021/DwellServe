"""One causal primary decision, repeated only when a committed input retires old context."""
from setup_local import *
from time import perf_counter_ns
CAL=json.loads((R/'fit.json').read_bytes())
HORIZONS=tuple(CAL['q'])
# Count loss events and on-time events on their shared event denominator.
LOSS=(1+CAL['stats']['loss']-CAL['stats']['within'])/(2+CAL['stats']['loss'])
COVER=max(0.,CAL['warm']-CAL['cold'])
PAIR=CAL['contested']
ARMS=('rank','spread','unpriced','joint')
def prob5(p):
    return sum(1-(1-p)**(x/300.)for x in HORIZONS)/len(HORIZONS)
def protected(options,slots,remove=()):
    scenarios=defaultdict(list)
    for sid,domain,value in options:
        if sid not in remove:scenarios[domain].append(value)
    return sum(sum(sorted(lst,reverse=True)[:slots])for lst in scenarios.values())

def controller(j,arm,model='learned'):
    preds=scores(j['seed'])if model=='learned' else {}
    class Current(make_controller('bound','safe')):
        def attach_group(self):
            super().attach_group()
            self.tally=Counter();self.cache_risk={};self.plan_costs=[]
        def p(self,h):
            t=int(self.now//60)*60
            if (h.id,t)not in self.cache_risk:
                u=preds.get((h.id,t))
                self.cache_risk[h.id,t]=prob5(u) if u is not None else self.match(h,HORIZONS,0.)
            return self.cache_risk[h.id,t]
        def current_cover(self,h,s):
            if s.state not in ('gen','think') or s.host not in self.live or self.H[s.host].leaving:return False
            if not s.sb_len or s.sb_len>s.ctx:return False
            rem=self.W['slo'] if s.state=='think' else self.admission_slack(s)
            rem-=self.queue(h)+max(self.delays)
            if s.state=='gen':
                l=self.books.get(s.id)
                pos=l.count(self.now)if l else int((self.now-s.gen_start)/self.steps.get(s.id,self.rate))
                behind=max(1,pos-(l.length if l else 0))
                rem-=self.rate*behind*(factor(1,s.ctx)if h.ngen else 1.)
            if rem<0:return False
            for at,n,is_output in self.edges(s,s.sb_len,s.ctx):
                if is_output:rem-=n*self.rate*(factor(1,at)if h.ngen else 1.)
                else:rem-=mixed(n,at)if h.ngen else self.g.t_pre(n,at)
                if rem<0:return False
            return True
        def price(self,s,p):
            return super().price(s,p)
        def seat(self,h,need,staying):
            if not h.sb:return 0.
            free=self.free(h,True)+int(staying)*need
            room=self.free(h,False)+int(staying)*need
            removed=set()
            for sid in sorted(h.sb,key=h.sb.get):
                if room>=need:break
                removed.add(sid);room+=h.sb[sid]
            opts=[]
            for sid in h.sb:
                old=self.S[sid]
                if not self.current_cover(h,old):continue
                src=self.H[old.host]
                group=src.gar if self.site=='synthetic' else src.id
                if self.site=='synthetic' and group==h.gar:continue
                opts.append((sid,group,COVER*self.p(src)*(1.-self.p(h))))
            cap=free//need
            return protected(opts,cap)-protected(opts,cap-1,removed)
        def choose(self,s,need,exclude,src):
            begin=perf_counter_ns()
            first=src is None
            x=s.calls[0 if first else s.k][0]
            slack=self.W['slo']-(self.now-s.t0 if first else 0.)
            plain=self.g.t_replay(x);co=mixed(x)
            choices=[]
            for h in self.live.values():
                stay=not first and src.id==h.id
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                if not stay and self.free(h,first)<need:continue
                count=len(h.prim)-int(stay)
                t=self.queue(h)+(co if h.ngen else plain)
                r=self.p(h)
                if arm=='rank':score=(r,count,t)
                elif arm=='spread':score=(count,r,t)
                else:
                    score=(r*LOSS+2*PAIR*count,count,t)
                choices.append(((int(t>slack),*score,int(not stay),h.id),h,r,count))
            if not choices:return
            win=min(choices,key=lambda u:u[0]);unpriced=win;delta=0.
            if arm=='joint':
                best=None
                for row in sorted(choices,key=lambda q:q[0]):
                    key,h,r,n=row
                    if best is not None and key>=best:break
                    cost=self.seat(h,need,h is src)
                    assert cost>=-1.e-10
                    total=key[:1]+(key[1]+cost,)+key[2:]
                    if best is None or total<best:win=row;best=total;delta=cost
            if self.scoring():
                self.tally.update(calls_made=1,cohost_any=int(win[-1]>0),switched_by_price=int(win[1].id!=unpriced[1].id),
                    cost=delta,sum_p=win[2],colocated_first=int(first and win[-1]>0),unavoidable=int(win[0][0]),reset=int(not first))
                self.plan_costs.append((perf_counter_ns()-begin)*1e-6)
            return win[1]
        def initial(self,s,need,exclude):
            self.places+=1;self.pending_retention=None
            assert need==self.W['agent_ctx_cap']+512
            h=self.choose(s,need,exclude,None)
            if h and self.scoring():
                self.c['admits']+=1;self.c['cohost']+=int(bool(h.prim))
            return h
        def remap(self,s):
            src=self.H[s.host]
            assert src.present and not src.leaving and s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None
            need=src.prim[s.id];self.drop_sb(s)
            h=self.choose(s,need,(),src)
            assert h is not None
            if self.scoring():self.c['reset_decisions']+=1
            if h.id==src.id:return
            before=(self.mass,self.primary_tokens,self.evictions)
            self.release_primary(src,s.id);self.reserve(h,s,need)
            assert (self.mass,self.primary_tokens,self.evictions)==before
            s.host=h.id;s.ctx=s.kv=0;s.epoch+=1
            if self.scoring():self.c['reset_moved']+=1
        def summary(self,*args):
            z=super().summary(*args)
            z.update(picks2=dict(self.tally),decision_p99=float(np.quantile(self.plan_costs,.99))if self.plan_costs else 0.)
            assert self.tally['calls_made']>=z['N']
            return z
    return Current

