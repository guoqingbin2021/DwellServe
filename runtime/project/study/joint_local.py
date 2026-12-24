"""Local paired replay harness for the same 17 fit schedules. Never runs a final test."""
import decision_fork as d
from retention_joint import Joint
from value_data import DATA,lock
import sys,json,pandas as pd,numpy as np,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
HOME=d.DIR/'local'
PHASE='primary-corrected'
ARMS=['original','risk','load','solo','simple','greedy','full','joint']
NOTE="""Pre-specified development comparison on 17 fit schedules only. Same 20%, 12%, 100 Mbps and 1s. Original matched bounded placement plus continuity. risk, load replace placement only. Other arms retain as much predicted recovery value as possible after new admission, with same cohost and foreground guard. Solo does not include retention cost in primary selection. Simple prices original evictions. Greedy uses density, full disallows prefix trimming. Joint optimizes exact restricted retention menus. All compare D and A, recovery, resource charges and tails. Do not select on monitoring groups. After detecting common-slot accounting in greedy, rescore its subset by the same top-k as exact. Repeat all arms unchanged and compare with the archived interrupted run and prior panel."""
def tasks():
    meta={it['seed']:it for it in lock()['roles'] if it['split']=='fit'}
    jobs=[dict(j,fold=meta[j['seed']]['group']) for j in d.sample() if j['seed'] in meta]
    assert len(jobs)==17
    return jobs
def model(arm,j):
    class Model(Joint):
        append_fee=d.append_cost()
        placement_policy=arm if arm in ['original','risk','load','solo'] else 'joint'
        simple=arm=='simple'
        exact=arm!='greedy'
        menu='full' if arm=='full' else 'flex'
    return Model
def compare(j,cls):
    seed=j['seed']
    job,pack,ref=d.packed(seed)
    assert all(job[k]==v for k,v in j.items()if k!='fold')
    z=d.runone(job,pack,'base.full',cls)
    for k in ['digest','timing_digest','N']:assert z[k]==ref['base'][k]
    assert z['mean_mem']<=20.00001 and z['N']>0
    return z
def one(args):
    phase,j,arm=args
    path=HOME/phase/f"{j['seed']}-{arm}.json.gz"
    if path.exists():return
    if phase==PHASE:cls=model(arm,j)
    else:
        import local_menu
        cls=local_menu.select(phase,arm,j)
    z=compare(j,cls)
    if arm=='original':
        base=d.packed(j['seed'])[-1]['base']
        assert all(z[k]==base[k] for k in d.KEYS)
    z['arm']=arm
    d.savez(path,z)
def collect(phase,jobs,arms):
    rows=[]
    for j in jobs:
        for arm in arms:
            path=HOME/phase/f"{j['seed']}-{arm}.json.gz"
            z=d.readz(path)
            rec=dict(panel='trace'if j['domain']=='trace'else 'synthetic',fold=j['fold'],seed=j['seed'],site=j['site'],domain=j['domain'],arm=arm)
            for k,v in z.items():
                if k not in rec and isinstance(v,(int,float,str)):rec[k]=v
            rec['gpu_h']=z['total_work_h']+z['R']
            rec['mem_area']=z['mean_mem']*z['N']
            rows.append(rec)
    df=pd.DataFrame(rows)
    df.to_csv(d.OUT/(phase+'-jobs.csv'),index=False)
    sums='N D A D_not_pre_late loss within onsite exposed_exits gpu_h live_network_gb repair_network_gb charged_network_gb repair_issued repair_finished stream_cap_drop trimmed positions_freed cohost redirections price_active admitted blocked choices ambiguous admitted_partial restricted transferred sent_calls silent prevented promoted sb_issued'.split()
    avg='delay_p99 ttft_p99 mean_mem switch_time_ms tick_time_ms planner_p99'.split()
    t=df.groupby(['panel','arm']).agg({**{k:'sum'for k in sums if k in df},**{k:'mean'for k in avg if k in df}}).reset_index()
    t['exit_pct']=100*t.onsite/t.exposed_exits;t['within_pct']=100*t.within/t.loss
    t.to_csv(d.OUT/(phase+'-panel.csv'),index=False)
    print(t[[k for k in 'panel arm D A loss within exit_pct gpu_h charged_network_gb trimmed redirections repair_issued'.split() if k in t]].round(3).to_string(index=False))
def study(phase,arms,note,sources,workers=16):
    jobs=tasks()
    folder=HOME/phase;folder.mkdir(exist_ok=True,parents=True)
    plan=dict(jobs=jobs,arms=arms,note=note,data=d.sha(DATA/'ready-manifest.json'),
               sources={k:d.sha(d.HERE/k) for k in sources+['joint_local.py','retention_joint.py','decision_fork.py']})
    p=folder/'plan.json'
    if not p.exists():
        with p.open('x')as f:json.dump(plan,f,indent=2)
    assert json.loads(p.read_bytes())==plan
    todo=[(phase,j,a) for j in jobs for a in arms if not (folder/f"{j['seed']}-{a}.json.gz").exists()]
    if todo:
        print('starting',phase,len(todo),flush=True)
        d.batch(todo,one,workers)
    collect(phase,jobs,arms)
if __name__=='__main__':study(PHASE,ARMS,NOTE,[])

