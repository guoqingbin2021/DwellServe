"""All summaries from on-disk measurements. Standard-library except for the bootstrap."""
from pathlib import Path
from collections import Counter,defaultdict
import datetime,csv,sys,hashlib,json,statistics,math
P=Path(__file__).resolve().parent
ARM=['retire','load','fixed_idle','fixed','bounded_idle','bounded']
TESTS=[(a,b)for a in ('fixed','bounded') for b in ('retire','load',a+'_idle')]
MET=['usable_pct','exit_pct','D10k','A10k']
def get(f):return json.loads(f.read_bytes())
def export(name,rows):
    file=P/(name+'.csv')
    with file.open('w',encoding='utf-8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def total(q):
    c=lambda k:sum(v[k] for v in q)
    m=lambda k:statistics.median(v[k]for v in q)
    N=c('N')
    row=dict(jobs=len(q),dates=len({r['day']for r in q}))
    for k in ('N','D','A','all_D','all_A','loss','within','gen','positive','usable','gen_within','inqueue','no_slot','no_prefix','missing_and_no_slot','queue_at_enqueue','chain','after_notice','after_notice_usable','after_notice_timely','exposed_exits','departures','all_losses','D_not_pre_late','F'):row[k]=c(k)
    assert c('N')>=c('A')>=c('D')and c('gen')>=c('gen_within')
    row.update(D10k=c('D')/N*1e4,A10k=c('A')/N*1e4,exit_pct=100*c('onsite')/c('exposed_exits'),usable_pct=100*c('usable')/c('gen'),gen_timely_pct=100*c('gen_within')/c('gen'),
        ttft_job_p99_median=m('ttft_p99'),mean_wait=c('wait_sum')/N,wait_job_p99_median=m('wait_p99'),peak=max(v['peak']for v in q),gpu_h=c('gpu'),network_GB=c('network'),mean_job_mem_pct=c('mean_mem')/len(q),gpu_recovery_h=c('R'),lease_count=c('leases'),charged_s=c('charged'),held_s=c('held'),extra_commits=c('queued_commits'),extra_new=c('queued_new'))
    return row
def row_for(arm,v):
    r=v['row'];p=v['policy']
    ev=v['events'];ls=v['losses'];gen=[e for e in ls if e['gen']]
    assert r['method']==arm
    assert r['loss']==len(ls)==sum(x for x,y in ev)
    assert r['within']==sum(e['within']for e in ls)==sum(y for x,y in ev)
    assert r['onsite']==sum(y/x for x,y in ev if x)
    assert r['gen']==len(gen)
    assert r['A_all_turns']==p['all_A']>=r['A']>=r['D']and r['A']==r['F']+r['U']
    assert r['peak']<=26000 and r['mean_mem']<=20.000001 and r['grid']=='m20' and r['rate']==100
    after=[a for a in gen if a['slack']>=a['hold']]
    seen=[x for x in gen if not x['prefix']]
    z={k:r[k] for k in ['site','day','seed','N','D','A','E','loss','within','gen','exposed_exits','onsite','D_not_pre_late','F','gpu','mean_mem','peak','ttft_p99','wait_p99','R']}
    z.update(arm=arm,departures=len(ev),network=r['charged_network_gb'],wait_sum=p['sum_wait'],held=p['held_time'],positive=sum(x['prefix']>0 for x in gen),usable=sum(x['usable']for x in gen),gen_within=sum(x['within']for x in gen),inqueue=sum(x['inqueue']>0 for x in gen),no_slot=sum(x['seat']==0 for x in gen),
        no_prefix=len(seen),missing_and_no_slot=sum(x['seat']==0 for x in seen),
        queue_at_enqueue=sum(x['why']=='pending_admission' for x in seen),chain=sum(x['why']=='chain' for x in seen),
        after_notice=len(after),after_notice_usable=sum(x['usable']for x in after),after_notice_timely=sum(x['within']for x in after))
    z.update({k:p.get(k,0)for k in ('all_losses','all_D','all_A','leases','charged','queued_commits','queued_new')})
    return z
def readsets():
    a=get(P/'extension-plan.json');b=get(P/'probe-plan.json')
    maps={q['seed']:q for q in a['jobs']+b['jobs']}
    assert len(maps)==216
    for plan in (a,get(P/'screen-plan-v3.json')):
        for f,h in plan['code'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
    for folder,jobs in [('screen',b['jobs']),('extra',a['jobs'])]:
        armset=[k for k in ARM if k!='fixed_idle' or folder=='extra']
        rows=[];data=[]
        for job in jobs:
            f=P/folder/f"{job['seed']}.json"
            v=get(f)
            assert set(v)==set(armset)
            for arm in armset:
                x=v[arm];r=x['row']
                assert r['seed']==job['seed']and r['site']==job['site']and r['day']==job['day']
                assert all(r[k]==v['retire']['row'][k]for k in ('N','digest','timing_digest','exits'))
                rows.append(row_for(arm,x));data.append((arm,x))
        yield folder,armset,rows,data
def analyze(folder,armset,rows):
    export(folder+'_by_job',rows)
    summaries=[]
    for site in ('all','jpl','caltech','palo'):
        for a in armset:
            selected=[x for x in rows if x['arm']==a and site in ('all',x['site'])]
            if not selected:continue
            row=dict(site=site,arm=a,**total(selected))
            summaries.append(row)
            if site=='all':
                print(a,*[round(row[k],3) for k in 'N D A all_D all_A loss within gen usable gen_within exit_pct usable_pct ttft_job_p99_median mean_wait gpu_h network_GB'.split()])
    export(folder+'_summary',summaries)
def bootstrap(rows,weekly=False):
    import numpy as np
    def unit(q):
        dt=datetime.date.fromisoformat(q['day'])
        return (dt-datetime.date(2020,3,1)).days//7 if weekly else dt
    keys=sorted({unit(r) for r in rows});n=len(keys)
    data=np.zeros((n,len(ARM),7))
    for q in rows:
        data[keys.index(unit(q)),ARM.index(q['arm'])]+=[q[k] for k in ('usable','gen','onsite','exposed_exits','D','A','N')]
    def compute(counts):
        x=(counts@data.reshape(n,-1)).reshape(-1,len(ARM),7)
        assert (x[:,:,[1,3,6]]>0).all()
        ratios=x[:,:,[0,2,4,5]]/x[:,:,[1,3,6,6]]*np.array([100,100,10000,10000])
        return np.stack([ratios[:,ARM.index(i)]-ratios[:,ARM.index(j)]for i,j in TESTS],axis=1).reshape(len(x),-1)
    obs=compute(np.ones((1,n)))[0]
    rng=np.random.default_rng(314159+int(weekly))
    vals=np.concatenate([compute(rng.multinomial(n,np.full(n,1/n),size=1000)) for i in range(30)])
    sd=vals.std(axis=0,ddof=1)
    assert (sd>0).all()
    cutoff=np.quantile(abs((vals-obs)/sd).max(axis=1),.95)
    out=[]
    for idx in range(len(obs)):
        i,j=TESTS[idx//4];k=MET[idx%4]
        lo,hi=obs[idx]+sd[idx]*np.array([-cutoff,cutoff])
        out.append(dict(unit='week' if weekly else 'date',units=n,a=i,b=j,metric=k,delta=obs[idx],lower=lo,upper=hi,sd=sd[idx],critical=cutoff))
        if not weekly:print(i,j,k,*[round(x,3)for x in [obs[idx],lo,hi]])
    return out
if __name__=='__main__':
    for folder,arms,rows,data in readsets():
        analyze(folder,arms,rows)
        if folder=='extra':export('paired_intervals',bootstrap(rows)+bootstrap(rows,True))
        if 'screen' in sys.argv:break

