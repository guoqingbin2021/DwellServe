"""Only read the existing strict development schedules, not the final holdout."""
from pathlib import Path
import sys,json,gzip,time,hashlib,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'deadline_handoff'
sys.path.insert(0,str(PREV))
from load_pressure import make_controller,read,save,d,check
from profile_cost import mixed,factor
from service import profile,UNIT
from time import perf_counter_ns
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jobs():
    assert sha(PREV/'bridge.json')=='b909b867c3caf94e322a6a60caf52096202a1ac2696bf73324c415005821e159'
    a=[e['j']for e in json.loads((PREV/'bridge.json').read_bytes())['tasks']if e['tag']=='historical']
    assert len(a)==156 and all(j['phase']=='validation' for j in a)
    return a
def ref(j):return read(PREV/'bridge'/f"{j['seed']}-bound_safe.json.gz")
def missing(m,s):return sum(max(0,b-max(a,s.sb_len))for a,b in m.spans.get(s.id,()))
def compare(z,b):
    check(z,b)
    for k in list(d.KEYS)+['place_hash','plan_hash','exits_detail','pauses','sets','calls','interruptions','charged_network_gb']:
        assert json.loads(json.dumps(z[k]))==b[k],(b['seed'],k)
def launch(func,items,workers=20):
    start=time.perf_counter()
    with ProcessPoolExecutor(workers)as p:
        for i,f in enumerate(as_completed([p.submit(func,t)for t in items]),1):
            f.result()
            if i%30==0 or i==len(items):print(i,len(items),round(time.perf_counter()-start),flush=True)
def evaluate(j,cls):
    return d.runone(j,d.clean_inputs(j),'base.full',cls)
def persist(p,z):
    q=p.with_suffix('.part')
    save(q,z)
    q.replace(p)

