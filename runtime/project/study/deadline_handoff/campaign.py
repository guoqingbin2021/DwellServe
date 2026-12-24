"""Read only existing jobs; persist each schedule in a separate file."""
from cadence import *
from device_plan import sha
from concurrent.futures import as_completed
import time
arms=['prior_share','one_share','two_share','four_share','receiver_share','prior_whole','prior_suffix','prior_min','receiver_min']
def source():
    spec=json.loads(panel.PLAN.read_bytes());panel.verify(spec)
    fit=lab.tasks()
    jobs=[dict(j,group='fit')for j in fit]+[dict(j,group='replay') for j in spec['jobs']]
    assert len(set(v['seed'] for v in jobs))==len(jobs)==89
    assert all(j['phase']=='train' for j in jobs)
    files=[P/f for f in ('scope.md','campaign.py','cadence.py','paused.py','windows_policy.py','opportunity.py','device.json')]+[panel.PLAN,lab.HOME/'live-check'/'plan.json']
    files+=[archive(j) for j in jobs]
    return dict(jobs=jobs,arms=arms,checks={f.relative_to(S).as_posix():sha(f) for f in files})
def archive(j):
    return (lab.HOME/'live-check' if j['group']=='fit'else panel.DEST)/f"{j['seed']}-risk_both.json.gz"
def check(z,base):
    for k in ('N','seed','exits','timing_digest','digest'):assert z[k]==base[k],k
    assert [(x['host'],x['t'])for x in z['exits_detail']]==[(x['host'],x['t'])for x in base['exits_detail']]
    assert 0<=z['D']<=z['A']<=z['N'] and z['A']==z['U']+z['F'] and z['D']<=z['E']
    assert z['peak']<=26000 and z['mean_mem']<=20.000001 and z['held']==z['linked']+z['discarded']
    assert z['network_checks']>=z['counts'].get('stream_packets',0)
    assert abs(sum(a['pause']for a in z['pauses'])-z['seconds'])<1e-6
    for a in z['pauses']:assert a['pause']<=a['debit']+1e-7 and a['debit']<=a['limit']+1e-7 and a['finish']<=a['slack']+1e-7
def job(task):
    j,a=task
    path=P/'replay'/f"{j['seed']}-{a}.json.gz"
    if path.exists():return
    fit=j['group']=='fit'
    q={k:x for k,x in j.items() if k!='group'}
    if fit:z=lab.compare(q,policy(a))
    else:z=d.runone(q,d.clean_inputs(q),'base.full',policy(a))
    ref=d.readz(archive(j))
    check(z,ref)
    if a=='prior_share':
        for k in list(d.KEYS)+['exits_detail','place_hash','plan_hash','ttft_p99','calls']:
            assert z[k]==ref[k],(j,k)
    z.update(group=j['group'],new_arm=a)
    tmp=path.with_suffix('.tmp')
    save(tmp,z);tmp.replace(path)
def run():
    cfg=source();lock=P/'lock.json'
    if not lock.exists():
        with lock.open('x',encoding='utf-8')as f:json.dump(cfg,f,sort_keys=True)
    assert cfg==json.loads(lock.read_bytes())
    print('locked',sha(lock),flush=True)
    (P/'replay').mkdir(exist_ok=True)
    items=[(j,a)for j in cfg['jobs'] for a in arms]
    start=time.perf_counter()
    with ProcessPoolExecutor(18)as pool:
        fs=[pool.submit(job,z)for z in items]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%45==0 or i==len(fs):print(i,len(fs),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':run()

