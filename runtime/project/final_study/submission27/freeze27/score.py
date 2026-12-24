"""Past-only dynamic risk ranking. No current-visit end is supplied to features."""
import os,sys,json,csv,gzip,hashlib
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date,timedelta
from email.utils import parsedate_to_datetime as parse
from zoneinfo import ZoneInfo
from statistics import median
from sklearn.ensemble import HistGradientBoostingClassifier
import numpy as np
P=Path(__file__).resolve().parent;D=P.parents[3];Q=P/'scores';Q.mkdir(exist_ok=True)
sites=('jpl','caltech','palo')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def inputs(site):
    records=list(csv.DictReader((D/'v5/datasets'/(site+'.csv')).open()))
    if site=='palo':
        for r in records:yield r['day'],int(r['start']),int(r['end']),r['group'],[]
        return
    local=ZoneInfo('America/Los_Angeles');cnt=0
    for x in read(D/'work/trace'/(site+'.json')):
        ts=parse(x['connectionTime']);a=ts.astimezone(local);day=str(a.date());m=a.hour*60+a.minute
        end=m+round((parse(x['disconnectTime'])-ts).total_seconds()/60)
        if end<=m:continue
        r=records[cnt];cnt+=1
        assert (r['day'],int(r['start']),int(r['end']))==(day,m,end)
        def clock(value):return m+(parse(value)-ts).total_seconds()/60+(a.second/60)
        changes=[]
        for u in x.get('userInputs')or []:
            if not u.get('modifiedAt')or not u.get('requestedDeparture'):continue
            changed=clock(u['modifiedAt'])
            changes.append((max(changed,m+a.second/60),clock(u['requestedDeparture'])))
        yield day,m,end,r['group'],sorted(changes)
    assert cnt==len(records)
def features(site,dow,a,t,hist,updates):
    hist=hist[-90:];ends=[b for x,b,w,e in hist];duration=[b-x for x,b,w,e in hist]
    predicted=[b-x+a for x,b,w,e in hist]
    same=[b for x,b,w,e in hist if w==dow]
    similar=[b for x,b,w,e in hist if abs(x-a)<=60]
    errors=[b-e for x,b,w,e in hist if e is not None]
    x=[sites.index(site),dow,a,t,t-a,a%60,t%60,int(dow>=5)]
    for vals in (ends,predicted,same,similar,ends[-8:]):
        good=[v for v in vals if v>t]
        x.extend([len(vals),len(good),(median(good)-t if good else -1),*(sum(v<=t+q for v in good)for q in (5,15,45))])
    x.extend([median(duration) if duration else -1,median(ends)-t if ends else -999,ends[-1]-t if ends else -999])
    declared=[d for when,d in updates if when<=t]
    d=declared[-1] if declared else None
    # Mask personal declarations unless an actual version is visible. No final charge fields.
    adj=median(errors) if len(errors)>=3 else 0
    x.extend([len(declared),d-t if d is not None else -9999,d-a if d is not None else -9999,
              (d+adj-t)if d is not None else -9999,len(errors),adj])
    return x
def build():
    held=read(P/'freeze.json')['tasks'];targets={(j['site'],j['day'])for _,j in held}
    pre='2019-07-01'
    assert all(d>=pre for s,d in targets)
    xx=[];yy=[];predict=[];stats=[]
    for s in sites:
        visits=defaultdict(list)
        for dt,a,b,u,c in inputs(s):visits[dt].append((a,b,u,c))
        hist=defaultdict(list);pending=[]
        for dt,rows in sorted(visits.items()):
            day=date.fromisoformat(dt);dow=day.weekday();before=str(day-timedelta(days=1))
            while pending and pending[0][0]<before:
                last_day,past=pending.pop(0)
                for a,b,u,c in past:
                    if u and b<=1440:hist[u].append((a,b,date.fromisoformat(last_day).weekday(),c[-1][1] if c and c[-1][0]<b else None))
            if dt<pre:
                for a,b,u,c in rows:
                    if a>=1020 or b<=900:continue
                    for t in range(900,1020,5):
                        if a<=t<b:
                            xx.append(features(s,dow,a,t,hist[u] if u else [],c));yy.append([int(b<=t+h) for h in (5,20)])
            elif (s,dt)in targets:
                # Store only a day and a local host index. Precompute all minutes without conditioning on survival.
                predict.append((s,dt,[(a,c,list(hist[u][-90:])if u else [])for a,b,u,c in rows]))
            pending.append((dt,rows))
        print('stage',s,len(xx),len(predict),flush=True)
    assert len(predict)==len(targets)
    x=np.asarray(xx,dtype=np.float32);y=np.array(yy);models=[]
    for i in (0,1):
        m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=14,min_samples_leaf=95,max_depth=5,l2_regularization=5,learning_rate=.075,random_state=1559,early_stopping=False).fit(x,y[:,i]);models.append(m)
    print('trained',len(x),y.sum(axis=0),flush=True)
    for ix,(s,d,rows) in enumerate(predict):
        keys=[];values=[];dow=date.fromisoformat(d).weekday()
        for i,(a,c,hist) in enumerate(rows):
            for t in range(max(a,960),1020):
                keys.append((i,t*60));values.append(features(s,dow,a,t,hist,c))
        z=np.asarray(values,dtype=np.float32)
        a5,a20=[m.predict_proba(z)[:,1] for m in models]
        z[:,-6:]=[0,-9999,-9999,-9999,0,0]
        b5,b20=[m.predict_proba(z)[:,1] for m in models]
        out=[[i,t,*[round(float(p),9)for p in v]]for (i,t),v in zip(keys,zip(a5,a20,b5,b20))]
        f=Q/f'{s}-{d}.gz';f.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0))
        stats.append(dict(site=s,day=d,file=f.name,digest=sha(f),hosts=len(rows)))
        if ix%50==0:print('score',ix,flush=True)
    assert len(stats)==len(targets)
    (Q/'lock.json').write_text(json.dumps(dict(source=sha(P/'score.py'),train=len(y),y5=int(y[:,0].sum()),y20=int(y[:,1].sum()),samples=stats),sort_keys=True),encoding='utf8')
if __name__=='__main__':build()
