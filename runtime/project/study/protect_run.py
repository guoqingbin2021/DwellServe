"""One protection study. The approved placement and first-wave matcher stay fixed."""
from policy_run import *
import policy_run,bridge_check
from prefix import Prefix
from unittest.mock import patch
from prefix_audit import Events,History
def simulate(j,pack,a,measured=True,truncate=None,perturb=False):
    active=a in ('exchange','deadline','density')
    class Controller(Prefix,Recovery):
        share=a!='deadline'
        calibrated=measured
    host='matched_bound' if active else a
    original=trials.factory
    def factory(E,arm,job,w):
        Parent,pol,first=original(E,arm,job,w)
        if a=='density':Parent.variant='greedy_switch_cut_band'
        return Parent,pol,first
    system=policy_run if measured else bridge_check
    with patch.object(system,'Recovery',Controller if active else Recovery),patch.object(trials,'factory',factory):
        if measured:
            result=policy_run.evaluate(j,pack,host,0.,truncate,perturb)
        else:
            assert not truncate and not perturb
            result=bridge_check.evaluate_old(j,pack,host,0.)
    if truncate is not None:return result
    result["arm"]=a
    return result

def block(arg):
    j,arms,model,p=arg
    pack=prepare(j)
    data=[]
    for a in arms:
        r=simulate(j,pack,a,model=="calibrated")
        if a in ("exchange","deadline","density"):
            assert r["counts"]["returned_tokens"]%256==0 if "returned_tokens"in r["counts"]else True
        data.append(r)
    assert len({(r['digest'],r['N'],r['exits'])for r in data})==1
    tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding="utf8")as f:f.write(dump(data))
    tmp.replace(p)
    return j['seed']
def lockfiles():
    checks=sources()
    for f in ['prefix_audit.py','prefix.py','protect_run.py','bridge_check.py','repair.py']:
        p=HERE/f
        checks[p.relative_to(ROOT).as_posix()]=digest(p)
    return checks
def run(tag,jobs,arms,model,notes,other=()):
    folder=HERE/"runs"/tag
    folder.mkdir(exist_ok=True)
    fp=folder/"plan.json"
    check=lockfiles()
    for f in other:
        p=HERE/f
        check[p.relative_to(ROOT).as_posix()]=digest(p)
    if not fp.exists():
        (folder/"source").mkdir()
        for k in check:
            p=ROOT/k
            if p.parent==HERE:shutil.copyfile(p,folder/"source"/p.name)
        cfg=dict(jobs=jobs,arms=arms,sources=check,model=model,notes=notes)
        fp.write_text(dump(cfg),encoding='utf8')
    cfg=json.loads(fp.read_bytes())
    assert cfg['sources']==check and cfg['arms']==arms and cfg['jobs']==jobs and cfg['model']==model
    todo=[]
    for j in cfg['jobs']:
        p=folder/(str(j['seed'])+'.json.gz')
        if not p.exists():todo.append((j,cfg['arms'],model,p))
    random.Random(1203).shuffle(todo)
    print('locked',digest(fp),len(todo),flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=16)as pool:
        pending=[pool.submit(block,t)for t in todo]
        for i,f in enumerate(as_completed(pending)):print(f.result(),i+1,len(todo),round(perf_counter()-start,1),flush=True)
    rows=[]
    for j in jobs:
        with gzip.open(folder/(str(j['seed'])+'.json.gz'),'rb')as f:z=json.load(f)
        assert [r['arm']for r in z]==arms
        for r in z:
            e=[q for x in r.pop("exits_detail")for q in x['loss']]
            assert len(e)==r['loss'] and sum(q['within']for q in e)==r['within']
            assert r['D_not_pre_late']<=r['D_in']<=r['D']<=r['A']<=r['N']
            assert r['peak']<=26000 and r['mean_mem']<=20.000001
            r.pop('recovery_plans',None)
            r.update(usable=sum(q['usable']for q in e),warm_miss=sum(q["usable"] and not q["within"]for q in e),
                cold_miss=sum(not q["usable"] and not q["within"]for q in e))
            for k,v in r.pop('counts').items():r["cnt_"+k]=v
            rows.append(r)
    save(tag+'-rows.csv',rows)
    print('done',len(rows))

if __name__=='__main__':
    run("protection_dev",schedule("dev"),["matched_bound","exchange","deadline","density"],"calibrated",
        "Development. 14 schedules from earlier training. No evaluation selected by significance.")

