"""Fixed strict development panels. No new dates or final-validation data."""
from pathlib import Path
import sys,json,csv,gzip,hashlib,time,math
P=Path(__file__).resolve().parent
PR=P.parent/'placement_recovery'
sys.path.insert(0,str(PR))
from cohort import jobs,train,d,read,persist,check,sha,strategy,controller,make_controller,pull,get_later,scores,decision,patch,Counter,fit_cost,launch,np,factor,mixed,perf_counter_ns,old,source
from base import compare
from functools import lru_cache
from contextlib import contextmanager
from collections import defaultdict
import pandas as pd
META=json.loads((PR/'cohort.json').read_bytes())
assert sha(PR/'cohort.json')=='c2cf4904960afe7ee79c8df4788cac77391329f824b2bfc80f1199147ac03e09'
def alljobs():
    return META['original']+META['later']
def phase(j):
    return 'original' if j['phase']=='validation' else 'fit'if j['seed']<3000000 else 'later'
def ref(j,a='duration'):
    if phase(j)=='later':return get_later(j,a)
    return pull(j,a)
@lru_cache(2)
def cache_job(key):
    j=json.loads(key)
    if phase(j)=='fit':return source(j)
    return j,d.clean_inputs(j)
def simulate(j,f):
    a,b=cache_job(json.dumps(j,sort_keys=True))
    if phase(j)=='fit':bl=old(j)
    else:bl=ref(j)
    assert b[-1]==bl['digest']
    if phase(j)=='later':
        pred={(i,t):y for i,t,y in get_later(j,'score')['pred']}
    else:pred=scores(j['seed'])
    with patch.object(decision,'scores',lambda seed:pred):
        z=d.runone(a,b,'base.full',f(j))
    check(z,bl)
    assert z['mem']==20 and z['work']==12 and z['speed']==100
    assert z['peak']<=26000 and z['mean_mem']<=20.000001 and z['held']==z['linked']+z['discarded']
    return z
def save_csv(rows,name):
    t=pd.DataFrame(rows);t.to_csv(P/(name+'.csv'),encoding='utf-8-sig',index=False)
    return t
def gap(self,s,limit=None):
    end=s.ctx if limit is None else limit
    return sum(max(0,min(b,end)-max(a,s.sb_len))for a,b in self.spans.get(s.id,()) if a<end and b>s.sb_len)
def touch(self,s):
    return s.host in self.live and not self.H[s.host].leaving and s.state in ('gen','think')and s.rec is None and s.ready is None
def marks(j):
    return dict(seed=j['seed'],site=j['site'],day=j['day'],panel=phase(j))

