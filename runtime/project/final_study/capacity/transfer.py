"""Paired task transfer. No alert timing, task selection, or endpoint selection by observed results."""
from ds_run2 import *
from bank import stable
from itertools import product
import random
OUT=P/'confirm'
METHODS=['unique','retire','load','keep','guard','gate']
CORE=['unique','retire','load','keep']
def jobs():
    records=json.loads((ROOT/'confirmation-lock.json').read_bytes())['jobs']
    js=[dict(r,seed=r['seed']+2000000,phase='transfer')for r in records]
    assert len(js)==len(set(x['seed']for x in js))==216
    return js
def design():
    js=jobs()
    limited=select(js,12)
    def cases(j):
        return [(j,100,'m20',METHODS)]+([(j,t,'m20',CORE)for t in (50,75)]+[(j,100,'w06',CORE)] if j in limited else [])
    cells=[v for j in js for v in cases(j)]
    files=[P/f for f in ['transfer.py','ds_guard.py','ds_run2.py','ds_binding.py','safety.py','tasks.json','issues.json','unseen.py']]
    files+=[ROOT/f for f in ['locked.py','trial.py','confirmation-lock.json','inference.py']]
    files+=[CR.parent/f for f in ['admission.py','journal.py','service.py','observe.py','workload.py','history_chain.py','notification_replay.py']]
    return dict(cells=cells,inputs={str(p.relative_to(ROOT.parent)):sha(p) for p in files},
        primary='Candidate unique vs retire, load, keep, guard and gate on all 216 dates/schedules, same new tasks, independent task and arrival seeds. Dates previously used. Unit is date, all same-day sites paired. D and A per 10000 and T, simultaneous over 15 contrasts. Secondary blocks 7 days. No optional stopping or subsequent method selection on this sample.',
        controls='All use receiver-bound metering, no stream if unbound at generation start, same 2-slot ledger, deadlines, notice and execution. Retire reclaims on irreversible lag. Keep omits that step. Load orders by placement occupancy. Gate adds terminal screening. Guard adds contingency price. Unique also ranks independent first recovery slots first.',
        diagnostic='Fixed hash balanced panel 12/site. Nested 50 and 75 percent of full initial requests using a separate seed. 100 percent arrivals with half work allowance. Equal ceilings, not equal realized costs. A, D, T, TTFT, work, traffic, timely affected events, grouped exits, raw counts. No claim of monotone dependence.')
def bank2():
    traces=json.loads((P/'tasks.json').read_bytes())
    assert len(traces)==1024
    known=wl.d.load(wl.d.DATA/'agent.json')
    prior=known+json.loads((ROOT/'tasks.json').read_bytes())+[v for n in ['new','smith']for v in wl.d.load(wl.d.DATA/(n+'.json'))]
    assert not ({k for k,v in traces}&{k for k,v in prior})
    assert not ({str(v)for k,v in traces}&{str(v)for k,v in prior})
    return known+traces,[k for k,v in traces]
bank2=lru_cache(1)(bank2)
def workload(j,prob):
    data,keys=bank2()
    orig=wl.d.load
    def substitute(p):
        return data if Path(p)==wl.d.DATA/'agent.json'else orig(p)
    with patch.dict(wl.base.cfg0['sections'],transfer=dict(task_keys=keys)),patch.object(wl.d,'load',substitute):
        b=list(d.clean_inputs(j))
    master=b[-1]
    if prob<100:
        rng=random.Random(3015529+j['seed'])
        b[7]=[u for u in b[7] if rng.random()<prob/100]
        assert b[7]
        b[-1]=wl.fingerprint([b[3],b[7]])
    unit,score=ft.rows(j,[(g,t,None,a,u)for g,t,_,a,u in b[3]])
    assert unit==60 and score and b[-1]==wl.fingerprint([b[3],b[7]])
    return b,score,master
def operate(item):
    lock,cell=item
    j,prob,g,methods=cell
    target=OUT/f"{j['seed']}-{prob}-{g}.json"
    if target.exists():
        assert json.loads(target.read_bytes())['lock']==lock
        return
    b,p,original=workload(j,prob)
    rows=[];orig=None;events=[]
    for method in methods:
        with patch.object(decision,'scores',lambda seed:p):z=d.runone(j,b,'base.full',candidate(j,method,g))
        if orig is None:orig=z
        check(z,orig,g);assert z['N']==len(b[7]) and z['digest']==b[-1]
        row=tidy(j,z,method,g,'transfer')
        row.update(rate=prob,master=original)
        rows.append(row)
        events.append([[len(ex['loss']),sum(int(r['within'])for r in ex['loss'])]for ex in z['exits_detail']])
    out=dict(lock=lock,rows=rows,exits=events)
    tmp=target.with_suffix('.part')
    tmp.write_text(json.dumps(out),encoding='utf8');tmp.replace(target)
if __name__=='__main__':
    assert __debug__
    conf=design()
    assert len(conf['cells'])==324
    OUT.mkdir(exist_ok=True)
    path=P/'transfer-lock.json'
    stable(path,conf)
    lock=sha(path)
    print('frozen',lock,datetime.datetime.now(datetime.timezone.utc),flush=True)
    m.launch(operate,[(lock,x)for x in conf['cells']],18)
    print('finished',flush=True)
