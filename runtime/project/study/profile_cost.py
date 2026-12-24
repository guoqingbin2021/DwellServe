"""Two-card calibration, independent card check. The policy never trains on card 2."""
import json,collections,statistics,math
from pathlib import Path
from functools import lru_cache
from workload import HERE,ROOT,digest,prepare,schedules,d,np,base,table
from analyze import save,OUT
from statistics import median
def records(card):
    folder=HERE/'runs'/'device'/str(card)
    cfg=json.loads((folder/'plan.json').read_bytes())
    for path,sha in cfg['sources'].items():assert digest(ROOT/path)==sha
    for p in cfg['prefix']:
        for n in cfg['length']:
            for it in range(cfg['repeats']):
                row=json.loads((folder/f'{p}-{n}-{it}.json').read_bytes())
                assert (row['card'],row['p'],row['n'],row['repeat'])==(card,p,n,it)
                x,y=sorted(row['values'],key=lambda v:v['on'])
                assert x['on']==0 and y['on']==1 and x["seconds"]>0 and y["overlap"]>0
                yield dict(card=card,p=p,n=n,i=it,first=row["order"][0],alone=x["seconds"],mixed=y["seconds"],
                  ratio=y["seconds"]/x["seconds"],post_alone=x['plus_one']-x['seconds'],post_mix=y["plus_one"]-y['seconds'],
                  interval_overlap=y["overlap"],decode_steps=y["completed_during"],same=int(row["same"]))
@lru_cache(None)
def grid(anchor=False):
    rates=collections.defaultdict(list)
    for card in [0,1]:
        for a in records(card):
            if a['n']<=1024:rates[a['p'],a['n']].append(a['alone']/table.measured(a['n'],a['p']) if anchor else a['ratio'])
    return {k:median(v) if anchor else max(1.,median(v))for k,v in rates.items()}
@lru_cache(200000)
def factor(n,p,anchor=False):
    # Clamp outside measured grid, linear interpolation inside.
    u=max(0.,min(1.,(n-256)/768))
    k=0 if p<=4096 else 4096
    v=min(1.,(p-k)/4096.)
    r=grid(anchor)
    lo,hi=[(1.-u)*r[z,256]+u*r[z,1024] for z in (k,k+4096)]
    return (1-v)*lo+v*hi
@lru_cache(100000)
def solo(n,p=0):
    return table.measured(n,p)*factor(n,p,True)
@lru_cache(120000)
def mixed(n,p=0):
    return sum(solo(min(n-j,1024),p+j)*factor(min(n-j,1024),p+j) for j in range(0,n,1024))
def configure(g):
    g.t_pre=solo
    g.t_replay.cache_clear()
    return g

@lru_cache(None)
def economics():
    # Estimate marginal missed calls per second of two-session coexistence.
    # Training prompts only. Independent phases, no queueing in this estimate.
    _,_,g,_,_,_,w,_,_=prepare(schedules("train")[0])
    configure(g)
    hist=base.cfg0["sections"]["train"]["task_keys"]
    keys=set(hist)
    bank=[v for k,v in d.load(ROOT/"v5/datasets/agent.json")if k in keys]
    rng=np.random.default_rng(4271)
    dec=seconds=0.;extra=calls=0
    for _ in range(4096):
        p=0
        for x,o,gap,reset,_ in d.requests(bank,rng,w):
            if reset:p=0
            duration=g.t_replay(x,p)
            new=mixed(x,p)
            extra+=int(duration<=w["slo"]<new)
            calls+=1
            compute=g.t_dec(1,p+x)*o
            dec+=compute
            seconds+=duration+compute+gap
            p+=x+o
    return dict(n=4096,calls=calls,extra=extra,decode_share=dec/seconds,
        cost_rate=2*extra*dec/(seconds*seconds),time=seconds)
def report():
    rows=[r for k in range(3)for r in records(k)]
    for r in rows:
        p,n=r["p"],r["n"]
        previous=sum(table.measured(min(n-j,1024),p+j)for j in range(0,n,1024))
        fresh=sum(solo(min(n-j,1024),p+j) for j in range(0,n,1024))
        relative=mixed(n,p)/fresh
        r.update(predicted=mixed(n,p),legacy=previous*1.15,raw_pct=100*abs(relative*previous/r['mixed']-1),
          local_legacy_pct=100*abs(fresh*1.15/r["mixed"]-1),
          abs_pct=100*abs(mixed(n,p)/r["mixed"]-1),legacy_pct=100*abs(1.15*previous/r["mixed"]-1),
          paired_pct=100*abs(relative/r["ratio"]-1),paired_legacy_pct=100*abs(1.15/r["ratio"]-1))
    save('device-pairs.csv',rows)
    sums=[]
    for label,cards in [('calibration',[0,1]),('device2',[2]),('all',[0,1,2])]:
        for p in [0,4096,8192]:
            for n in [256,1024,2048]:
                z=[r for r in rows if r['p']==p and r['n']==n and r['card']in cards]
                sums.append(dict(group=label,p=p,n=n,repeat=len(z),**{k:median(r[k]for r in z)for k in (
                    'alone','mixed','ratio','post_alone','post_mix','abs_pct','legacy_pct','raw_pct','local_legacy_pct','paired_pct','paired_legacy_pct')},same=sum(r['same'] for r in z)))
    save('device-summary.csv',sums)
    for i in (0,1,2):
        z=[r for r in rows if r['card']==i]
        print(i,len(z),sum(r['same'] for r in z),min(r['interval_overlap']for r in z),
              sum(r['decode_steps']>0 for r in z),*[round(median(r[k]for r in z),3) for k in ('abs_pct','legacy_pct','raw_pct','local_legacy_pct','paired_pct','paired_legacy_pct')])
    print(grid(),economics())
if __name__=='__main__':report()

