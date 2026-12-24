"""Exact comparison to the previous 35-date replay. No policy fitting."""
from policy_run import *
from diagnose import evaluate as repeat
from repair import schedule as prior_schedule

A=['bound','load','joint','timer','frugal','risk','risk_full','load_full',
   'coupled','matched_bound','priced','greedy','without_value']
def evaluate_old(job,pack,arm,unit):
    E,R,g,hosts,dw,dur,w,tasks,sig=pack
    w=dict(w,work_frac=.12)
    use=arm in ('coupled','priced','without_value','greedy')
    grouped=arm in ('coupled','matched_bound','greedy','without_value')
    fixed=arm in ('matched_bound','bound')
    mapped='joint_greedy' if arm=='greedy' else 'joint' if use or fixed else arm
    Parent,pol,mode=trials.factory(E,mapped,job,w)
    class Sim(Recovery,Admission,Probe,Observe,Parent):pass
    Sim.first='bound' if fixed else mode
    Sim.site=job['site']
    Sim.rate_price=use
    Sim.price_existing=arm!='without_value'
    Sim.unit=unit
    Sim.loss_prob=exposed()
    Sim.reorder=grouped
    sim=Sim(g,hosts,dw,None,dur,dict(pol,limit=.2,on_notice=E.noop),w,job['seed'])
    inject(sim,E,hosts,tasks)
    sim.attach_group()
    start=perf_counter()
    sim.run(w['t_end'])
    assert not sim.waiting and not sim.pending and sim.route is None
    result=sim.summary(job,arm,20,12,sig,R,perf_counter()-start)
    result.update(sim.reduce(result))
    result['dispatch_hash']=fingerprint(sim.dispatch)
    return result

def worker(param):
    job,dest,unit=param
    pack=prepare(job)
    with gzip.open(HERE/"runs/repair"/dest.name,'rb')as f:original={r["arm"]:r for r in json.load(f)}
    # Repeat bound and load with the bridge harness, leave the other six original references intact.
    rows=[]
    for a in A:
        if a in original and a not in ['bound','load']:
            r=original[a]
            r["reused"]=1
        else:
            r=evaluate_old(job,pack,a,unit)
            if a in original:
                for k in ['place_hash','plan_hash','digest','D','A','H','G','loss','ready1','D_in','D_not_pre_late','peak','calls']:
                    assert r[k]==original[a][k],(k,a,job)
                r["exact_repeat"]=1
            r.pop("exits_detail")
        assert r['digest']==pack[-1] and r['arm']==a
        rows.append(r)
    assert len({(r["digest"],r["N"],r["exits"])for r in rows})==1
    tmp=dest.with_suffix(".tmp")
    with gzip.open(tmp,'wt',encoding='utf8')as f:f.write(dump(rows))
    tmp.replace(dest)
    return job['seed']

def main():
    path=HERE/'runs'/'bridge'
    path.mkdir(exist_ok=True)
    plan=path/'plan.json'
    checks=sources()
    for p in [HERE/'repair.py',HERE/'bridge_check.py',HERE/'runs/repair/plan.json']+list((HERE/'runs/repair').glob("*.json.gz")):
        checks[p.relative_to(ROOT).as_posix()]=digest(p)
    if not plan.exists():
        cfg=dict(jobs=[j for j,_ in prior_schedule()],arms=A,unit=economics()["cost_rate"],sources=checks,
           analysis="Post-hoc. Reuse the previous 35 dates and 24 stress schedules. Baseline exact control replication. Test updated policy under original physics; controls bound and load rerun, six unchanged controls linked. No independent validation.")
        plan.write_text(dump(cfg),encoding="utf8")
    cfg=json.loads(plan.read_bytes())
    assert cfg['sources']==checks
    todo=[]
    for job in cfg['jobs']:
        p=path/(str(job['seed'])+'.json.gz')
        if not p.exists():todo.append((job,p,cfg['unit']))
    random.Random(571).shuffle(todo)
    print("locked",digest(plan),len(todo),flush=True)
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=16) as pool:
        jobs=[pool.submit(worker,q)for q in todo]
        for i,f in enumerate(as_completed(jobs)):
            print(f.result(),i+1,len(jobs),round(perf_counter()-t,1),flush=True)
    rows=[]
    for job in cfg["jobs"]:
        with gzip.open(path/(str(job['seed'])+'.json.gz'),'rb')as f:batch=json.load(f)
        assert [r["arm"]for r in batch]==A
        for r in batch:
            for k,v in r.pop('counts').items():r["cnt_"+k]=v
            rows.append(r)
    save('bridge-rows.csv',rows)
    print('replicated',sum(r.get('exact_repeat',0)for r in rows),'reused',sum(r.get('reused',0)for r in rows))
if __name__=='__main__':main()

