"""Same inputs, controls and accounting for the measured interference scenario."""
from diagnose import Probe,Observe,FILES,save,OUT,dump,perf_counter,ProcessPoolExecutor
from workload import HERE,ROOT,np,json,collections,d,prepare,source_map,inject,require,schedules,datetime,random,digest,fingerprint
from profile_cost import configure,grid,economics
from admission import Admission,Recovery,Measured
import trials,sys,gzip,shutil,csv
from functools import lru_cache
from concurrent.futures import as_completed
from pathlib import Path

@lru_cache(None)
def exposed():
    # Fixed estimate obtained before new replays, using old development schedules alone.
    with (OUT/"diagnose-summary.csv").open(encoding="utf-8-sig")as f:
        r=next(v for v in csv.DictReader(f) if v['group']=='trace' and v['stage']=='factor' and v['arm']=='bound')
    return (1+int(r['D_not_pre_late']))/(2+int(r['loss']))

def evaluate(job,pack,arm,unit,truncate=None,perturb=False):
    E,R,g,hosts,dw,dur,w,tasks,signature=pack
    w=dict(w,work_frac=.12,beta_pre=max(grid().values())-1)
    configure(g)
    use_price=arm in ('coupled','priced','without_value','greedy')
    group=arm in ('coupled','matched_bound','without_value','greedy')
    fixed=arm in ('bound','matched_bound')
    route='joint_greedy' if arm=='greedy' else 'joint' if use_price or fixed else arm
    Parent,pol,first=trials.factory(E,route,job,w)
    class Sim(Recovery,Admission,Measured,Probe,Observe,Parent):pass
    Sim.first='bound' if fixed else first
    Sim.site=job['site']
    Sim.rate_price=use_price
    Sim.price_existing=arm!='without_value'
    Sim.loss_prob=exposed()
    Sim.unit=unit
    Sim.reorder=group
    if perturb:
        hosts=[(c,t,e+6. if truncate<e<21000 else e,a,u)for c,t,e,a,u in hosts]
        tasks=[(t,z)for t,z in tasks if t<=truncate]
    sim=Sim(g,hosts,dw,None,dur,dict(pol,limit=.20,on_notice=E.noop),w,job['seed'])
    inject(sim,E,hosts,tasks)
    sim.attach_group()
    t=perf_counter()
    sim.run(w['t_end']if truncate is None else truncate)
    assert not sim.waiting and not sim.pending and sim.route is None
    if truncate is not None:return sim
    row=sim.summary(job,arm,20,12,signature,R,perf_counter()-t)
    row.update(sim.reduce(row))
    row['dispatch_hash']=fingerprint(sim.dispatch)
    row['recovery_plans']=sim.dispatch
    return row

def schedule(tag):
    if tag=='dev':
        return [schedules("train")[i]for i in (0,1,8,9,16,17,24,25,26,27,36,37,38,39)]
    assert tag=='test'
    jobs=[]
    for k,site in enumerate(('jpl','caltech','palo')):
        data=d.records(site)
        present=collections.Counter(t for t,a,b,u in data if a<=960<b)
        all_days={t for t,a,b,u in data}
        ok=sorted(t for t,n in present.items()if t>='2020-03-01' and n>=8 and datetime.date.fromisoformat(t).weekday()<4 and
            str(datetime.date.fromisoformat(t)+datetime.timedelta(days=1)) in all_days)
        for i,t in enumerate(sorted(random.Random(2700000+k).sample(ok,24))):
            jobs.append(dict(phase='validation',day=t,site=site,profile='8B',seed=2700000+100*k+i,domain='trace',work_frac=.12))
    for shift in [False,True]:
        for i in range(24):
            seed=2700500+int(shift)*100+i
            jobs.append(dict(phase="validation",day=str(seed),seed=seed,site="synthetic",slots=16,group_size=(1,4)[i%2],shift=shift,
                    domain='shift' if shift else 'regular',profile='8B',work_frac=.12))
    return jobs
ARMS=['coupled','bound','matched_bound','priced','greedy','without_value','joint','risk','load','timer','frugal','risk_full','load_full']
def batch(param):
    job,arms,unit,path=param
    pack=prepare(job)
    data=[evaluate(job,pack,arm,unit)for arm in arms]
    assert len({(r['digest'],r['N'],r['exits']) for r in data})==1
    assert all(r['D']<=r['A']<=r['N'] and r["peak"]<=26000 for r in data)
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8')as f:f.write(dump(data))
    tmp.replace(path)
    return job['seed']
def sources():
    checks=source_map(FILES+['admission.py','profile_cost.py','measure.py','policy_run.py'])
    for p in [OUT/'diagnose-summary.csv']+[q for k in (0,1) for q in (HERE/'runs'/'device'/str(k)).glob("*.json")]:
        checks[p.relative_to(ROOT).as_posix()]=digest(p)
    return checks
def plan(tag):
    folder=HERE/'runs'/('policy_'+tag)
    row=folder/'plan.json'
    if not row.exists():
        folder.mkdir()
        cfg=dict(jobs=schedule(tag),arms=ARMS,history=economics(),exposure=exposed(),sources=sources(),
           description="Measured scenario for all arms. 20% KV, 12% work with common conservative billing. Price from train bank only. Cold/warm first-slot matching for tied exposures. No fees.",
           analysis="D10 primary; A10 guard. Candidate coupled vs bound, priced, matched_bound, greedy, without_value, timer, frugal. Group all trace schedules by calendar date. 30k bootstrap replicates, 14 simultaneous bands. Others secondary. Synthetic schedules by timing and shock size. Report failures; no tuning to test.")
        row.write_text(dump(cfg),encoding="utf8")
        (folder/"source").mkdir()
        for f in FILES+['admission.py','profile_cost.py','measure.py','policy_run.py']:
            shutil.copyfile(HERE/f,folder/"source"/f)
    cfg=json.loads(row.read_bytes())
    assert cfg['sources']==sources() and cfg['arms']==ARMS
    return folder,cfg
def main(tag):
    folder,cfg=plan(tag)
    todo=[]
    for job in cfg["jobs"]:
        p=folder/(str(job["seed"])+".json.gz")
        if not p.exists():todo.append((job,cfg['arms'],cfg["history"]["cost_rate"],p))
    random.Random(401).shuffle(todo)
    print('locked',digest(folder/'plan.json'),len(todo),flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=16)as pool:
        fut={pool.submit(batch,p):p[0] for p in todo}
        errors=[]
        for i,f in enumerate(as_completed(fut)):
            try:print(f.result(),i+1,len(todo),round(perf_counter()-start,1),flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                errors.append((fut[f],repr(e)))
    if errors:raise ValueError(errors[:2])
if __name__=='__main__':main(sys.argv[1])

