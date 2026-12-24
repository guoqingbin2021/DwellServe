"""Historical landmark models fit only pre-July-2019 visits or independent regular synthetic draws."""
import os
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[s]='1'
from workload import *
import pickle
from bisect import bisect_right
from statistics import median
from collections import defaultdict
MODEL=HERE/'runs'/'hazard'
SITES=('jpl','caltech','palo')
BEFORE='2019-07-01'
def trace_x(site,dow,a,t,l):
    # No current visit discharge time here. History contains only closed, prior visits.
    users=l if len(l)<=120 else l[-120:]
    ages=[b for start,b in users if abs(start-a)<=120]
    ends=ages if len(ages)>=5 else [b for start,b in users]
    alive=[b for b in ends if b>t]
    return [SITES.index(site),dow,a,t,t-a,len(users),len(ages),len(alive),
           median(ends)if ends else -1,median(alive)-t if alive else -1,
           *(sum(t<b<=t+h for b in ends)for h in [5,15,30]),
           *(sum(b<=t+h for b in ends)for h in [0,5,15,30]),
           *(b for b in ([-1]*3+[u[-1]for u in users[-3:]])[-3:])]
@lru_cache(None)
def archive(site):
    days=defaultdict(list)
    for dt,a,b,u in d.records(site):
        if dt<BEFORE:days[dt].append((a,b,u))
    return days
def dataset(site,train=True):
    samples=[];labels=[];history=defaultdict(list);last=None
    for dt,visits in sorted(archive(site).items()):
        dow=datetime.date.fromisoformat(dt).weekday()
        if train:
            for a,b,u in visits:
                if b<=960 or a>=1020:continue
                logs=history.get(u,())if u else ()
                for t in range(960,1020,5):
                    if a<=t<b:
                        samples.append(trace_x(site,dow,a,t,logs));labels.append(int(b<=t+5))
        for a,b,u in visits:
            if u and b<=1440:history[u].append((a,b))
    return samples,labels,history
def synth_x(t,a):
    return [t,a,t-a]
def synthetic():
    xs=[];y=[]
    for seed in range(4012300,4012700):
        for _,a,b,_,_ in d.shocks(seed,4,1):
            for t in range(0,1200,15):
                if a<=t<b:
                    xs.append(synth_x(t,a));y.append(int(b<=t+120))
    return xs,y
def sources():
    return {x.relative_to(ROOT).as_posix():digest(x)for x in [HERE/'forecast_train.py',HERE/'workload.py',
             ROOT/'v5/datasets/jpl.csv',ROOT/'v5/datasets/caltech.csv',ROOT/'v5/datasets/palo.csv',Path(d.__file__)]}
def fit():
    from sklearn import __version__
    from sklearn.ensemble import HistGradientBoostingClassifier
    MODEL.mkdir(exist_ok=True)
    design=dict(sources=sources(),scikit=__version__,cutoff=BEFORE,
        note='Decide per landmark given elapsed time. Trace label leave within 300s, synthetic 120s. Historical features only, no current visitor end, prior day adaptive statistics limited to training interval only. Train regular synthetic only. No current trajectory or user identifiers in exported rows. Two fixed histogram gradient boosted binary models.')
    plan=MODEL/'plan.json'
    if not plan.exists():plan.write_text(json.dumps(design,indent=2),encoding='utf-8')
    assert json.loads(plan.read_bytes())==design
    for name in ['trace','synthetic']:
        if name=='trace':
            x=[];y=[]
            for site in SITES:
                a,b,_=dataset(site)
                x.extend(a);y.extend(b)
        else:x,y=synthetic()
        estimator=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=80,
            max_depth=5,l2_regularization=3,learning_rate=.08,random_state=9447,early_stopping=False)
        estimator.fit(np.asarray(x,dtype='float64'),np.asarray(y,dtype=int))
        assert estimator.n_iter_==75
        p=MODEL/(name+'.pkl')
        with p.open('wb')as f:pickle.dump(estimator,f)
        print(name,len(y),sum(y),digest(p),flush=True)
@lru_cache(3)
def frozen(site):return dataset(site,False)[2]
@lru_cache(None)
def load_model(tag):
    assert json.loads((MODEL/'plan.json').read_bytes())['sources']==sources()
    with (MODEL/(tag+'.pkl')).open('rb')as f:return pickle.load(f)
def rows(job,hosts):
    site=job['site'];keys=[];xx=[]
    if site=='synthetic':
        mode='synthetic';unit=15
        for i,(_,a,_,_,_)in enumerate(hosts):
            for t in range(0,1200,unit):
                if a>t+unit:continue
                keys.append((i,t));xx.append(synth_x(max(t,a),a))
    else:
        mode='trace';unit=60
        assert job['day']>=BEFORE
        dow=datetime.date.fromisoformat(job['day']).weekday();hist=frozen(site)
        for i,(_,a,_,minute,u)in enumerate(hosts):
            if a>=61200:continue
            personal=hist.get(u,())if u else ()
            for t in range(960,1020):
                if t<minute:continue
                keys.append((i,t*60));xx.append(trace_x(site,dow,minute,t,personal))
    predictions=load_model(mode).predict_proba(np.asarray(xx,dtype='float64'))[:,1]
    return unit,dict(zip(keys,map(float,predictions)))
if __name__=='__main__':fit()
