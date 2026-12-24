"""Full strict replay over original schedules. One guard, no fitting."""
from campaign import *
from safe_plan import spec as guard_spec
from constrained_import import spread
from functools import lru_cache
levels=['bound','spread','risk','load']
old=S/'placement_recheck'
def configuration():
    a=json.loads((old/'lock.json').read_bytes())
    orig=json.loads((P/'lock.json').read_bytes())
    assert source()==orig
    c=guard_spec()
    assert sha(P/'guard.json')=='419d7a068dbec4f975b18b72447b44e9e676a023e08615ed6eb763bac51b479a'
    dig={q['seed']:q['digest'] for q in a['features']}
    tasks=[]
    for j in a['jobs']:
        tasks.append(dict(j=j,tag='historical',digest=dig[j['seed']],arms=[x+'_'+y for x in levels for y in ('share','safe')]))
    for j in orig['jobs']:
        if j['group']!='replay':continue
        v=read(P/'replay'/f"{j['seed']}-prior_share.json.gz")
        tasks.append(dict(j={k:t for k,t in j.items()if k!='group'},tag='prior',digest=v['digest'],arms=['bound_safe']))
    assert len(tasks)==228 and sum(len(t['arms'])for t in tasks)==1320
    files=[P/x for x in ['bridge.py','bridge.md','constrained_import.py','guard.json','lock.json','resume_guard.py']]+[old/'lock.json',S/'placement_balance/constrained_placement.py']
    return dict(tasks=tasks,files={x.relative_to(S).as_posix():sha(x)for x in files},calibration=c['cal'])
def make_controller(role,rule):
    static=guard_spec()['cal']
    class Protected(Cadence,Pause,panel.algo.controller('risk_both')):
        packets='prior'
        policy='suffix'if rule=='safe'else'share'
        balance=role if role in ('risk','load')else 'bound'
        def initial(self,s,need,exclude):
            if role!='spread':return super().initial(s,need,exclude)
            return spread(self,s,need,exclude)
        def admission_slack(self,s):
            return super().admission_slack(s)
        def kick(self,h):
            # Only change the planning allowance. The same solo service times are charged
            # to the incumbent, and the other delay forecasts stay on the original scale.
            if self.policy!='suffix':return super().kick(h)
            z=head(self,h)
            if not z:return super().kick(h)
            j,t,s=z
            key=(t.id,t.k,t.epoch)
            if j.done==0 and key not in self.completed:
                self.completed.add(key)
                c=costs(self,j)
                slack=self.W['slo']-(self.now-t.call_t)
                limit=self.admission_slack(s)
                step=self.steps[s.id]
                available=(limit-max(static['step'],step))/static['inflate']
                opt=select(c,slack,available,step,'suffix')
                if opt is not None:
                    info=dict(**opt,call=key,other=(s.id,s.k,s.epoch),start_time=self.now,limit=limit,
                        slack=slack,step=step,pause=0.,slices=0,wait=0.)
                    self.audit.append(info);self.issued[key]=info
            ticket=self.issued.get(key)
            if ticket and (s.id,s.k,s.epoch)==ticket['other'] and j.done//1024>=ticket['start']:
                n=min(j.n-j.done,1024)
                if ticket['pause']+static['inflate']*self.g.t_pre(n,j.p0+j.done)+max(ticket['step'],static['step'])>ticket['limit']+1.e-9:
                    del self.issued[key]
            return super().kick(h)
    return Protected
@lru_cache(3)
def packed(s):
    return d.clean_inputs(json.loads(s))
def run_arm(arg):
    t,arm=arg
    j=t['j'];seed=j['seed'];location,rule=arm.split('_')
    path=P/'bridge'/f'{seed}-{arm}.json.gz'
    if path.exists():return
    pack=packed(json.dumps(j,sort_keys=True))
    assert pack[-1]==t['digest']
    z=d.runone(j,pack,'base.full',make_controller(location,rule))
    assert z['digest']==t['digest'] and z['N']==len(pack[-2])
    check(z,z)
    z.update(algorithm=arm,sample=t['tag'])
    tmp=path.with_suffix('.tmp')
    save(tmp,z);tmp.replace(path)
def lock():
    plan=configuration();reg=P/'bridge.json'
    if not reg.exists():
        with reg.open('x')as f:json.dump(plan,f,sort_keys=True)
    assert plan==json.loads(reg.read_bytes())
    print('bridge',sha(reg),flush=True)
    return plan
def run_all():
    plan=lock();(P/'bridge').mkdir(exist_ok=True)
    with ProcessPoolExecutor(20)as pool:
        start=time.perf_counter()
        fs=[pool.submit(run_arm,(t,a))for t in plan['tasks']for a in t['arms']]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%60==0:print(i,len(fs),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    if 'freeze' in sys.argv:lock()
    else:run_all()

