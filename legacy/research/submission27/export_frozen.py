from pathlib import Path
import json,sys,gzip,collections,hashlib,csv
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'analysis'))
import budget
p=json.loads((H/'freeze.json').read_bytes())
plan=hashlib.sha256((H/'freeze.json').read_bytes()).hexdigest()
rows=[];events=[]
for panel,jobs in p['panels'].items():
    for j in jobs:
        z=json.loads(gzip.decompress((H/'validation'/(str(j['seed'])+'.gz')).read_bytes()))
        assert z['plan']==plan and z['panel']==panel and z['seed']==j['seed']
        assert [r['arm']for r,e in z['rows']]==p['arms']
        for r,e in z['rows']:
            assert len(e)==r['departures'] and sum(x for x,y in e)==r['loss'] and sum(y for x,y in e)==r['within']
            assert sum(y/x for x,y in e if x)==r['onsite']
            rows.append(dict(panel=panel,**r))
            for k,(x,y) in enumerate(e):events.append(dict(seed=j['seed'],arm=r['arm'],exit=k,lost=x,timely=y))
budget.write('validation_jobs',rows);budget.write('exits',events)
print(len(rows),len(events))
