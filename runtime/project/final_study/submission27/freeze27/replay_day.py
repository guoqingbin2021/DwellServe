"""Replay frozen policies from sanitized day inputs. A visit index replaces the original source key."""
import sys,os,json,gzip,hashlib,functools
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'joint27'))
import jrun as runner
from jrun import *
import jproof,ftrack,numpy as np
Q=HERE;C=json.loads((Q/'freeze.json').read_bytes())
def build(j,a,pred):
    if a=='legacyload_load_marg':return ftrack.build(j,'lease_load_marg',pred)
    return jproof.build(j,a,pred)
def supply(j,k):
    raw=d.read(Q/'inputs'/f"{j['seed']}.gz")
    t=v.t;E,R=t.wl.d.engine()
    w=raw['w'];g=E.GPU(str(t.wl.d.DATA/'8B.json'),w['cap_tokens'])
    g.t_pre=billed;g.t_replay=functools.lru_cache(maxsize=90000)(g.t_replay)
    def expand(z):return [x for x,num in z for _ in range(num)]
    hours={int(i):expand(s) for i,s in raw['hours'].items()}
    class Dwell(E.DwellModel):
        def profile(self,m,i):
            a=raw['profiles'][i-1];b=hours[int(m//60)%24]
            return (expand(a) if a is not None else b),b
    dw=Dwell([])
    hosts=[tuple(x)for x in raw['visits']]
    tasks=[(a,[tuple(c)for c in calls])for a,calls in raw['requests']]
    rawpack=[E,R,g,hosts,dw,{'agent':np.asarray(raw['dur'])},w,tasks,t.wl.fingerprint([hosts,tasks])]
    b,_=d.thin(j,rawpack,k)
    def mapping(key):return {(i,t):r for i,t,r in raw[key]}
    return b,mapping('baseline'),mapping('forecast')

def run(cfg):
    j,k,arms,dirname,lock=cfg
    out=Q/dirname/f"{j['seed']}-{k}-20.gz"
    if out.exists():assert d.read(out)['tag']==lock;return
    swap_table()
    b,h,pred=supply(j,k)
    rows={};ref=None
    grid=[20,*churn.plan['grid']['base'][1:]]
    with clocks(b),patch.object(d.base,'trace',audit_loan.trace),patch.dict(churn.plan['grid'],{'fixed':grid}):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(graphservice(fallback(runner.controller(j,arm,pred,flags,'replay_day'),b[0].Job,'off')),audit)
            x,z=d.simulate(j,b,h,'fixed',arm,ref,make)
            if ref is None:ref=z
            r=x['row'];assert len(flags)==r['N']
            for bit,item in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(m&(1<<bit))for m in flags.values())==r[item]
            x.update(why=z['why'],seal=z['seal'],audit=audit,mask=flags,diag=z.get('causes',[]))
            rows[arm]=x
    v.emit(out,dict(tag=lock,rows=rows))
