"""New issue-level evaluation of a frozen simulator. No training, threshold or device-cost changes."""
from trial import *
import workload as wl
import forecast_train as ft
from functools import lru_cache
from datetime import date,timedelta
import inspect
from bank import stable
CONF=ROOT/'confirmation'
CAND='duration.release'
ARMS=['duration.old','duration.keep','duration.step','duration.only','rank.release','spread.release','flat.release',CAND]
def dates():
    # Enumerate from connection counts, without any policy outcomes.
    out=[]
    seen={(x['site'],x['day'])for x in alljobs()+m.train()}
    for si,site in enumerate(('jpl','caltech','palo')):
        raw=wl.d.records(site)
        days=Counter(k for k,a,b,u in raw if a<=960<b);have={k for k,a,b,u in raw}
        eligible=sorted(k for k,n in days.items() if k>='2020-03-01' and (site,k)not in seen and n>=8 and
            date.fromisoformat(k).weekday()<4 and str(date.fromisoformat(k)+timedelta(days=1))in have)
        for i,k in enumerate(eligible):
            out.append(dict(seed=712270000+si*10000+i,site=site,day=k,phase='smith_test',domain='trace',profile='8B',work_frac=.12))
    assert len(out)==len({x['seed']for x in out})and not {x['seed']for x in out}&{x['seed']for x in alljobs()}
    return out
@lru_cache(1)
def bank():
    b=json.loads((ROOT/'tasks.json').read_bytes())
    orig=wl.d.load(wl.d.DATA/'agent.json')
    earlier=[item for name in ['new','smith']for item in wl.d.load(wl.d.DATA/f'{name}.json')]
    assert not {x[0]for x in b}&{x[0]for x in orig+earlier}
    assert not {str(x[1])for x in b}&{str(x[1])for x in orig+earlier}
    assert len(b)==1024 and len(set(x[0]for x in b))==len(b)
    return orig+b,[x[0]for x in b]
@lru_cache(1)
def pack(s):
    j=json.loads(s)
    b,keys=bank()
    load=wl.d.load
    def read_data(p):
        if Path(p)==wl.d.DATA/'agent.json':return b
        return load(p)
    with patch.dict(wl.base.cfg0['sections'],smith_test=dict(task_keys=keys)),patch.object(wl.d,'load',read_data):
        bundle=d.clean_inputs(j)
    assert bundle[-1]==wl.fingerprint([bundle[3],bundle[7]])
    host_features=[(g,t,None,a,u)for g,t,_,a,u in bundle[3]]
    unit,values=ft.rows(j,host_features)
    assert unit==60 and values
    return bundle,values,None
def proof():
    jobs=dates()
    v=ROOT.parents[1]
    files=[ROOT/k for k in ['locked.py','trial.py','bank.py','plan.json','issues.json','tasks.json','inference.py']]
    files += [CR/k for k in ('matched.py','maintain.py','common.py','backup.py','matched.json')]
    files += [CR.parent/'placement_recovery'/k for k in ('decision.py','duration.py','cohort.json','fit.json','duration.json')]
    files += [CR.parent/k for k in ('workload.py','forecast_train.py','runs/hazard/trace.pkl','mechanism.py','service.py','history_chain.py','journal.py','continuity.py','profile_cost.py')]
    files += [wl.d.DATA/k for k in ['agent.json','8B.json','caltech.csv','jpl.csv','palo.csv','new.json','smith.json']]
    files += [Path(wl.d.__file__)]
    cfg=dict(arms=ARMS,settings=GRID['m20'],candidate=CAND,jobs=jobs,files={p.relative_to(v).as_posix():sha(p)for p in files},
        analysis='All eligible dates together. Sessions are the denominator for D and A, affected exits for recovery. Include all 7x3 contrasts regardless of sign. Paired max-standardized date bootstrap with 30000 multinomial draws. Repeat on fixed seven-day groups. Report costs separately and by site. No selection of the best-looking site, date or seed. No claims of site independence.',
        purpose='One-time evaluation of existing simulator operating parameters and contract, not a live hardware placement experiment. The 1 s extension rule is not a hardware latency bound. Raw calendar sources may overlap earlier exploratory studies, issue bank and schedule seeds are disjoint from the tracked banks. Recalibrate before hardware deployment.')
    stable(ROOT/'confirmation-lock.json',cfg);return cfg
def execute(task):
    j,a=task;file=CONF/f"{j['seed']}-{a}.json.gz"
    if file.exists():
        assert read(file)['lock']==sha(ROOT/'confirmation-lock.json')
        return
    pack0=pack(json.dumps(j,sort_keys=True))
    z=run(j,a,'m20',pack0)
    assert z['digest']==pack0[0][-1] and z['N']==len(pack0[0][7])
    z['lock']=sha(ROOT/'confirmation-lock.json');m.persist(file,z)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable checks')
    print('eligible',Counter(j['site']for j in dates()),'new issues',len(bank()[1]),flush=True)
    if sys.argv[1]=='prep':
        j=dates()[0];bo,p,_=pack(json.dumps(j))
        print('setup only',len(bo[7]),len(p),bo[-1])
    elif sys.argv[1]=='run':
        CONF.mkdir(exist_ok=True)
        spec=proof()
        print('LOCK',sha(ROOT/'confirmation-lock.json'),datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
        m.launch(execute,[(j,a)for j in spec['jobs'] for a in ARMS],22)

