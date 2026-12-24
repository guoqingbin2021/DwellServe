"""Disjoint SWE-smith issue set and fresh workload/notification random draws. Reuse site-day blocks."""
from pathlib import Path
import sys
Q=Path(__file__).resolve().parent;P=Q.parent
sys.path.insert(0,str(P.parent/'source27'))
from ledger_probe import v
from strict2 import weekend,datetime,json
from functools import lru_cache
from contextlib import nullcontext
t=v.t
@lru_cache(1)
def bank():
    data=json.loads((Q/'tasks.json').read_bytes())
    prior=[r for n in ['agent','new','smith']for r in t.wl.d.load(t.wl.d.DATA/(n+'.json'))]
    for f in [P/'tasks.json',P.parent/'source27/guard/tasks.json',P.parent/'source27/tasks.json',P.parent/'capacity27/tasks.json',P.parent/'continuity27/tasks.json',P.parent/'recovery_design/tasks.json',P.parent/'allocation/tasks.json',P.parent/'tasks.json',P.parents[1]/'tasks.json',P.parents[1]/'capacity/tasks.json']:prior+=json.loads(f.read_bytes())
    keys=[k for k,y in data]
    assert len(set(keys))==len(data)==424 and len({str(y)for k,y in data})==424
    assert not (set(keys)&{k for k,y in prior})
    assert not ({str(y)for k,y in data}&{str(y)for k,y in prior})
    return t.wl.d.load(t.wl.d.DATA/'agent.json')+data,keys
def heldout():
    bank()
    tasks=[('fresh',dict(j,seed=903800000+i))for i,(ph,j)in enumerate(v.readplan())]
    assert len(tasks)==len({(j['site'],j['day']) for ph,j in tasks})==350
    return tasks
def fresh(j):
    data,keys=bank()
    date=datetime.date.fromisoformat(j['day'])
    selected={str(date),str(date+datetime.timedelta(days=1))}
    orig=t.wl.d.load
    def load(p):
        return data if p==t.wl.d.DATA/'agent.json' else orig(p)
    def raw(site):
        return [x for x in weekend.raw(site)if x[0]in selected or datetime.date.fromisoformat(x[0]).weekday()<5]
    rec=t.patch.object(t.wl.d,'records',raw)if date.weekday()>=5 else nullcontext()
    with t.patch.dict(t.wl.base.cfg0['sections'],transfer=dict(task_keys=keys)),t.patch.object(t.wl.d,'load',load),rec:
        b=list(t.d.clean_inputs(j))
    unit,p=t.ft.rows(j,[(g,t0,None,a,u)for g,t0,_,a,u in b[3]])
    assert unit==60 and p and b[7] and b[-1]==t.wl.fingerprint([b[3],b[7]])
    return b,p
if __name__=='__main__':
    v.stable(Q/'holdout.json',dict(tasks=heldout(),sources={n:v.digest(Q/n) for n in ['tasks.json','issues.json','bank.py','split.py']},
        note='Hold for one final evaluation after policy selection. The original 350 site-days are repeated. New issue IDs, distinct token lengths, arrivals and notification draws. Same engine and concentration of departures. No new site, calendar or model claim.'))
    print(len(heldout()),v.digest(Q/'holdout.json'))
