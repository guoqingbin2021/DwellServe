"""First correction to the small round adapter only. Use the frozen one-second recovery queue check after a cut."""
from pathlib import Path
from timing import sha,load
from rounds import Q,Clock,schedule,save
import rounds as base
import json,inspect,sys,math
def fixed_source():
    assert sha(Q/'rounds.py')==load(Q/'diagnosis_lock.json')['frozen']['verify27/rounds.py']
    src=inspect.getsource(base.run)
    def change(a,b):
        nonlocal src
        assert src.count(a)==1
        src=src.replace(a,b)
    change('        tick=1;', '        rechecks=[];next_retry=None\n        tick=1;')
    change('                kill=dev.kill(h.id)','                next_retry=math.floor(fault)+1\n                kill=dev.kill(h.id)')
    change('            elif now>=tick:', '''                if now>=next_retry:
                    if sim.admit_q:
                        before=list(sim.admit_q)
                        sim.drain_admit()
                        rechecks.append([now,before,list(sim.admit_q)])
                    next_retry=math.floor(now)+1
            elif now>=tick:''')
    change('data=dict(job=job,','data=dict(rechecks=rechecks,waiting=list(sim.admit_q),job=job,')
    return src
def make():
    env=vars(base).copy()
    exec(compile(fixed_source(),'<restore periodic admission>','exec'),env)
    return env['run']
fixed=make()
def replay(which):
    jobs=schedule()
    gpu=which=='device'
    assert which in ['clock','device']
    root=Q/('retry_device'if gpu else 'retry_clock')
    root.mkdir(exist_ok=True)
    old=load(Q/'hardware/schedule.json')
    assert old['jobs']==jobs and old['plan']==sha(Q/'controller_plan.json')
    for f,h in old['source'].items():assert sha(Q/f)==h
    record=dict(affected=list(range(12,24)),reason='The 12 five-client observations all left a recovery in the admission queue without a periodic retry. The first 12 never queue a recovery.',repair=sha(Path(__file__)),lock=sha(Q/'diagnosis_lock.json'),jobs=jobs[12:],seconds=5,deadline=1,platform=which)
    plan=root/'schedule.json'
    if plan.exists():assert load(plan)==record
    else:plan.write_text(json.dumps(record,sort_keys=True,indent=1)+'\n',encoding='utf8')
    if gpu:
        from resident import Farm
        farm=Farm(Q/'reference')
    else:farm=Clock()
    try:
        for i in range(12,24):
            j=jobs[i]
            if (root/f'{i:02d}.gz').exists():continue
            assert j['clients']==5
            if gpu:farm.boot()
            z=fixed(j,farm)
            if gpu:z['hardware']=farm.meta
            save(root,i,z)
            print('periodic checks',len(z['rechecks']),'pending',z['waiting'],flush=True)
    finally:
        if gpu:farm.close()
if __name__=='__main__':replay(sys.argv[1])
