"""Post-hoc ablation. Same observed exit batch, candidate edges and fallback; change assignment only."""
from policy_run import *
from bridge_check import evaluate_old
from unittest.mock import patch
import admission
import pandas as pd
def greedy(n,hosts,edges):
    chosen={};reserved=set()
    for (sid,h),(warm,time)in sorted(edges.items(),key=lambda x:(not x[1][0],x[1][1],x[0])):
        if sid in chosen or h in reserved:continue
        chosen[sid]=h
        reserved.add(h)
    return chosen
def warm_only(n,hosts,edges):return {}
def worker(args):
    task,unit,p=args
    condition,j=task
    pack=prepare(j)
    data=[]
    for mode,solver in (('warm_first',warm_only),('edge_greedy',greedy),('match',admission.assignment)):
        # Workers have separate address spaces. Restore the original function on each exit.
        with patch.object(admission,'assignment',solver):
            fn=evaluate if condition=='new_dates_calibrated' else evaluate_old
            r=fn(j,pack,'matched_bound',unit)
        r.pop('exits_detail',None)
        r.pop('recovery_plans',None)
        r.update(selector=mode,condition=condition)
        data.append(r)
    assert len(set(r['digest']for r in data))==1
    tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8')as f:f.write(dump(data))
    tmp.replace(p)
    return j['seed']
def main():
    folder=HERE/'runs/recovery_check'
    folder.mkdir(exist_ok=True)
    path=folder/'plan.json'
    files={'original_dates':('bridge','bridge-rows.csv'),'new_dates_original':('isolate','isolate-rows.csv'),'new_dates_calibrated':('policy_test','policy-test-rows.csv')}
    checks=sources()
    for p in [HERE/'check_recovery.py',HERE/'bridge_check.py',HERE/'repair.py']+[OUT/f for _,f in files.values()]:
        checks[p.relative_to(ROOT).as_posix()]=digest(p)
    if not path.exists():
        tasks=[]
        for condition,(key,filename)in files.items():
            cfg=json.loads((HERE/'runs'/key/'plan.json').read_bytes())
            for j in cfg['jobs']:
                if condition=='new_dates_calibrated' or j['domain']!='trace':tasks.append((condition,j))
        assert len(tasks)==192
        path.write_text(dump(dict(tasks=tasks,unit=economics()['cost_rate'],sources=checks,
            note="Same grouping and placement. Primary diagnostic on all shifted four-device shocks. Warm-first queue, warm then short feasible edge greedy, exact first-slot matching. Secondary tests, no cloud.")),encoding='utf8')
    cfg=json.loads(path.read_bytes())
    assert cfg['sources']==checks
    dest=lambda t:folder/(t[0]+str(t[1]['seed'])+'.json.gz')
    todo=[(t,cfg['unit'],dest(t))for t in cfg['tasks'] if not dest(t).exists()]
    random.Random(7428).shuffle(todo)
    print(digest(path),len(todo),flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=16)as pool:
        jobs=[pool.submit(worker,p)for p in todo]
        for i,f in enumerate(as_completed(jobs)):print(f.result(),i+1,len(todo),round(perf_counter()-start,2),flush=True)
    rows=[]
    for t in cfg['tasks']:
        with gzip.open(dest(t),'rb')as f:data=json.load(f)
        for r in data:
            for k,v in r.pop('counts').items():r["cnt_"+k]=v
            rows.append(r)
    save('recovery-check-rows.csv',rows)
    panel=pd.DataFrame(rows)
    results=[];totals=[]
    for condition,(_,filename)in files.items():
        original=pd.read_csv(OUT/filename)
        known=original[original.arm=='matched_bound'].set_index('seed')
        d=panel[panel.condition==condition]
        replay=d[d.selector=='match'].set_index('seed')
        for k in ['digest','D','A','loss','ready1','within','place_hash','plan_hash','dispatch_hash']:
            assert np.array_equal(known.loc[replay.index,k].to_numpy(),replay[k].to_numpy()),k
        for (domain,size),v in d.groupby(['domain',d.group_size.fillna(0)]):
            a=v[v.selector=='match'].sort_values('seed')
            days=sorted(a.day.unique())
            rng=np.random.default_rng(503)
            weights=rng.multinomial(len(days),[1/len(days)]*len(days),size=30000)[:,np.searchsorted(days,a.day)].astype(float)
            weights/=weights.sum(axis=1,keepdims=True)
            for key,x in v.groupby('selector'):
                x=x.sort_values('seed')
                assert np.array_equal(x.seed.to_numpy(),a.seed.to_numpy())
                meta=dict(condition=condition,domain=domain,size=int(size),selector=key)
                totals.append(dict(**meta,**{k:x[k].sum()for k in ['N','D','A','H','loss','within','cnt_matched','cnt_batched','cnt_groups','cnt_solver_us']}))
                if key=='match':continue
                for k in ['D','A']:
                    delta=1e4*(a[k].to_numpy()-x[k].to_numpy())/a.N.to_numpy()
                    lo,hi=np.quantile(weights@delta,[.025,.975])
                    results.append(dict(**meta,metric=k,mean=delta.mean(),low=lo,high=hi,lower=int(sum(delta<0)),tied=int(sum(delta==0)),higher=int(sum(delta>0))))
    save("recovery-check.csv",totals)
    save("recovery-paired.csv",results)
    print('verified',len(panel),flush=True)
if __name__=='__main__':main()

