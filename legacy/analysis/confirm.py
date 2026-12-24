"""Paired date-cluster uncertainty. Never pool the two calendar panels."""
from budget import *
import collections,datetime as dt
import numpy as np
STAGES=('issues','calendar')
ARMS=('retire','keep','repair','cost','limited')
def read(name):
    with (W/(name+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
def root():
    cast=['N','within','loss','onsite','exposed_exits','D','A','gpu','network','wait_sum','ttft_p99','gen','gen_within','multi','multi_timely','multi_lost','all_D','all_A','departures','peak','local','paid','releases']
    rows=read('validation_jobs')
    by=collections.defaultdict(list)
    for r in rows:
        for k in cast:r[k]=float(r[k])
        by[r['seed']].append(r)
    assert len(by)==350 and len(rows)==1750
    for v in by.values():
        assert {q['arm'] for q in v}==set(ARMS)
        assert len({(q['timing'],q['digest'],q['N'],q['site'],q['day'],q['departures'])for q in v})==1
        for q in v:assert 0<=q['D']<=q['A']<=q['N'] and q['peak']<=26000 and q['within']<=q['loss']
    return rows
def summary(rows):
    import statistics
    out=[]
    for ph in STAGES:
        for site in ['all','jpl','caltech','palo','friday','weekend']:
            for a in ARMS:
                chosen=[v for v in rows if v['arm']==a and v['panel']==ph and (site in ('all',v['site'])or site=='friday' and dt.date.fromisoformat(v['day']).weekday()==4 or site=='weekend' and dt.date.fromisoformat(v['day']).weekday()>=5)]
                if not chosen:continue
                z=reported(calc(chosen))
                z.update(ttft=statistics.median(x['ttft_p99']for x in chosen))
                for k in ['gen','gen_within','multi','multi_timely','multi_lost','all_D','all_A','departures','releases','paid','local']:z[k]=int(sum(q[k]for q in chosen))
                out.append(dict(panel=ph,site=site,arm=a,days=len(chosen),dates=len({x['day']for x in chosen}),**z))
                if site=='all':print(ph,a,*[round(z[k],3)for k in ['N','T','within','loss','D','A','gpu','network','wait','ttft']])
    write('validation_summary',out)
def ci(rows,week):
    rng=np.random.default_rng(271027)
    sample=[];est=[];sizes=[]
    for ph in STAGES:
        z=[q for q in rows if q['panel']==ph and q['arm'] in ARMS[:2]]
        def group(q):
            t=dt.date.fromisoformat(q['day'])
            return (t-dt.date(2019,7,1)).days//7 if week else t
        keys=sorted({group(q)for q in z});n=len(keys);sizes.append(n)
        v=np.zeros((n,2,5))
        for r in z:
            v[keys.index(group(r)),ARMS.index(r['arm'])]+=[r[k]for k in ('onsite','exposed_exits','D','A','N')]
        def effect(c):
            s=(c@v.reshape(n,10)).reshape(-1,2,5)
            assert (s[:,:,1]>0).all()and(s[:,:,4]>0).all()
            y=np.stack([s[:,:,0]*100/s[:,:,1],s[:,:,2]*10000/s[:,:,4],s[:,:,3]*10000/s[:,:,4]],axis=-1)
            return y[:,0]-y[:,1]
        est.append(effect(np.ones((1,n)))[0])
        sample.append(np.concatenate([effect(rng.multinomial(n,np.full(n,1./n),size=1000))for _ in range(30)]))
    mean=np.concatenate(est)
    data=np.concatenate(sample,axis=1)
    sd=data.std(axis=0,ddof=1)
    active=sd>0
    cut=np.quantile((abs(data[:,active]-mean[active])/sd[active]).max(axis=1),.95)
    out=[]
    for i,x in enumerate(mean):
        s=cut*sd[i]
        out.append(dict(group='week'if week else 'date',panel=STAGES[i//3],clusters=sizes[i//3],metric=['T_pp','D10k','A10k'][i%3],estimate=x,low=x-s,high=x+s))
    return out
if __name__=='__main__':
    rows=root()
    summary(rows);write('intervals',ci(rows,False)+ci(rows,True))
