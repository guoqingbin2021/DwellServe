from decision import *
from functools import lru_cache
def config():
    paths=[R/n for n in ('scope.md','decision.py','setup_local.py','replay.py','calibrate.py','fit.json')]
    paths +=[ft.MODEL/'trace.pkl',ft.MODEL/'plan.json',S/'forecast_train.py',S/'recovery_choice/base.py',PREV/'bridge.json',PREV/'bridge.py',PREV/'paused.py']
    paths+=list((R/'fit').glob('*.gz'))+list((R/'forecast').glob('*.gz'))
    for j in jobs():
        for role in ['bound','risk','load','spread']:paths.append(PREV/'bridge'/f"{j['seed']}-{role}_safe.json.gz")
    return dict(source={str(p.relative_to(S).as_posix()):sha(p)for p in sorted(paths)},jobs=jobs(),arms=list(ARMS))
def lock():
    m=config();p=R/'plan.json'
    if not p.exists():
        with p.open('x')as f:json.dump(m,f,sort_keys=True)
    assert m==json.loads(p.read_bytes())
    print('plan',sha(p),flush=True)
    return m
@lru_cache(3)
def get(t):return source(json.loads(t))
def trial(item):
    j,arm=item;seed=j['seed']
    file=R/'results'/f'{seed}-{arm}.json.gz'
    if file.exists():return
    task,p=get(json.dumps(j,sort_keys=True))
    b=old(j)
    assert p[-1]==b['digest']==read(R/'forecast'/f'{seed}.json.gz')['digest']
    z=d.runone(task,p,'base.full',controller(j,arm))
    check(z,b)
    assert z['work']==12 and z['speed']==100 and z['mem']==20
    z.update(method=arm)
    persist(file,z)
if __name__=='__main__':
    (R/'results').mkdir(exist_ok=True)
    m=lock()
    launch(trial,[(j,a)for j in m['jobs']for a in m['arms']],26)

