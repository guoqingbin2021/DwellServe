"""Read-only access to strict calibration schedules and prior JPL/Caltech/Palo development data."""
from pathlib import Path
import sys,json,math,time,gzip,hashlib
from functools import lru_cache
from collections import Counter,defaultdict
R=Path(__file__).resolve().parent
S=R.parent
sys.path.insert(0,str(S/'recovery_choice'))
from base import jobs,ref,sha,persist,launch,check,read,d,make_controller,PREV,factor,mixed
import forecast_train as ft
import joint_local as lab
from profile_cost import solo
import numpy as np
def train():
    initial=json.loads((PREV/'lock.json').read_bytes())
    return [{k:v for k,v in x.items() if k!='group'}for x in initial['jobs'] if x['group']=='fit'and x['domain']=='trace']
def source(j):
    if j['phase']=='train':
        a,b,_=d.packed(j['seed'])
        return a,b
    return j,d.clean_inputs(j)
def data(j):return source(j)[1]
def old(j,role='bound'):
    if j['phase']=='train':return read(PREV/'replay'/f"{j['seed']}-prior_share.json.gz")
    return read(PREV/'bridge'/f"{j['seed']}-{role}_safe.json.gz")
def run(j,c):
    a,b=source(j)
    return d.runone(a,b,'base.full',c)
def prepare(j):
    file=R/'forecast'/f"{j['seed']}.json.gz"
    if file.exists():return
    p=data(j)
    assert j['day']>=ft.BEFORE=='2019-07-01'
    # Only start minute and pseudonymous group are read by the frozen feature extractor.
    redacted=[(g,t,None,a,u)for g,t,_,a,u in p[3]]
    unit,pr=ft.rows(j,redacted)
    assert unit==60
    persist(file,dict(seed=j['seed'],digest=p[-1],pred=[[i,t,x]for (i,t),x in pr.items()]))
@lru_cache(3)
def scores(seed):
    f=read(R/'forecast'/f'{seed}.json.gz')
    return {(i,t):v for i,t,v in f['pred']}
if __name__=='__main__':
    (R/'forecast').mkdir(exist_ok=True)
    print('history',ft.BEFORE,sha(ft.MODEL/'trace.pkl'),flush=True)
    launch(prepare,train()+jobs(),13)

