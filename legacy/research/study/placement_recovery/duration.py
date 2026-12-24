"""Loss exposure and residual contention until the first context renewal."""
from overlap_fit import *
THIRD=['duration','flat','duration_seat','legacy']
@lru_cache(None)
def fit_cost():
    z=parameters2()
    rate=z['unpaused_mixed_late']/z['seconds']
    ages=sorted(a for j in train()for a in read(R/'fit'/f"{j['seed']}.json.gz")['ages'])
    t=np.array(ages);sums=np.r_[0.,np.cumsum(t)]
    def g(x):
        n=t.searchsorted(x)
        return (sums[n]+(len(t)-n)*x)/len(t)
    # E integral from zero to peer lifetime of E min(T_new, x) dx / E lifetime
    integ=np.diff(np.r_[0.,t])*((np.r_[0.,g(t)[:-1]]+g(t))*.5)
    flat=float(np.dot(integ,np.arange(len(t),0,-1))/sums[-1])
    table=[]
    for a in range(math.ceil(t[-1])):
        r=t[t>a]-a
        table.append(float(g(r).mean()))
    assert min(table)>0 and table[0]>=flat
    return dict(train=z,flat=flat,per_sec=rate,table=table)
def protocol():
    spec()
    root=R/'duration.json'
    p=['run_marginal.py','fix.json','marginal.json','duration.md','duration.py','overlap_fit.py']+[f"training/{j['seed']}.json.gz"for j in train()]
    cfg=dict(inputs={k:sha(R/k)for k in p},params=fit_cost(),arms=THIRD,jobs=jobs())
    if not root.exists():
        with root.open('x')as f:json.dump(cfg,f,sort_keys=True)
    assert cfg==json.loads(root.read_bytes())
    print('third',sha(root),cfg['params']['flat'],cfg['params']['per_sec'],flush=True)
    return cfg
def strategy(j,arm):
    assert arm in THIRD
    c=fit_cost()
    class Plan(controller(j,'rank','original' if arm=='legacy'else 'learned')):
        def attach_group(self):
            super().attach_group()
            self.birth={}
        def duration_cost(self,h,s):
            if len(h.prim)==int(s.id in h.prim):return 0.
            other=next(i for i in h.prim if i!=s.id)
            age=int(self.now-self.birth.get(other,-1.e6))
            assert age>=0
            T=c['table'][age] if age<len(c['table'])and arm!='flat' else c['flat']
            return c['per_sec']*T
        def choose(self,s,need,exclude,src):
            begin=perf_counter_ns()
            first=src is None
            x=s.calls[0 if first else s.k][0]
            slack=self.W['slo']-(self.now-s.t0 if first else 0.)
            plain=self.g.t_replay(x);co=mixed(x)
            rows=[]
            for h in self.live.values():
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                if h is not src and self.free(h,first)<need:continue
                n=len(h.prim)-int(h is src)
                assert n in (0,1)
                t=self.queue(h)+(co if h.ngen else plain)
                p=self.p(h)
                raw=(int(t>slack),p*LOSS,n,t,int(h is not src),h.id)
                extra=self.duration_cost(h,s)if n else 0.
                key=raw[:1]+(raw[1]+extra,)+raw[2:]
                rows.append((key,h,raw,extra,p))
            if not rows:return
            pure=min(rows,key=lambda row:row[2])
            baseline=min(rows,key=lambda row:row[0])
            best=baseline;fee=0.
            if arm=='duration_seat':
                bound=None
                for row in sorted(rows,key=lambda v:v[0]):
                    key,h=row[:2]
                    if bound is not None and key>=bound:break
                    f=self.seat(h,need,h is src)
                    assert f>=-1.e-10
                    full=key[:1]+(key[1]+f,)+key[2:]
                    if bound is None or full<bound:bound=full;fee=f;best=row
            key,h,raw,paid,p=best
            self.birth[s.id]=self.now
            if self.scoring():
                self.tally.update(calls_made=1,cohost_any=raw[2],switched_by_price=int(best[1] is not pure[1]),
                    saved_pair=int(pure[2][2]>raw[2]),added_pair=int(pure[2][2]<raw[2]),
                    seat_change=int(h is not baseline[1]),cost=fee,sum_p=p,competition=paid,
                    exposure_debit=raw[1]-pure[2][1],competition_released=pure[3]-paid,
                    colocated_first=int(first and raw[2]),unavoidable=raw[0],reset=int(not first))
                self.plan_costs.append((perf_counter_ns()-begin)*1.e-6)
            return h
    return Plan
def third(item):
    j,mode=item;seed=j['seed'];p=R/'results'/f'{seed}-{mode}.json.gz'
    if p.exists():return
    task,pack=get(json.dumps(j,sort_keys=True))
    b=old(j)
    assert pack[-1]==b['digest']==read(R/'forecast'/f'{seed}.json.gz')['digest']
    z=d.runone(task,pack,'base.full',strategy(j,mode))
    check(z,b)
    assert z['mem']==20 and z['work']==12 and z['speed']==100
    z.update(method=mode)
    persist(p,z)
def report3(cfg):
    arms=BASE+list(ARMS)+SECOND+THIRD
    df=analyze(cfg['jobs'],arms,pull,'third_')
    pairs=[('duration',a)for a in arms if a!='duration']
    oldpairs=PAIRS+[('marginal',a)for a in arms[:-len(THIRD)] if a!='marginal']
    z=infer(df,pairs,['D','A'],513687,'third_intervals')
    infer(df,pairs,['F','U','E','D_not_pre_late','gpu_h','charged_network_gb'],513687,'third_secondary')
    infer(df,oldpairs+pairs,['D','A'],513687,'all_primary')
    print(z[z.block==1][['reference','metric','total','low','high']].round(2).to_string(index=False))
if __name__=='__main__':
    cfg=protocol()
    if 'report'not in sys.argv:launch(third,[(j,a)for j in cfg['jobs']for a in THIRD],25)
    report3(cfg)
