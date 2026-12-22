"""Aggregate complete matched task blocks. Quota matching randomizes between adjacent session masks."""
import csv,json,sys,math
from pathlib import Path
W=Path(__file__).resolve().parent
def write(name,rows):
    assert rows
    with (W/(name+'.csv')).open('w',encoding='utf8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def calc(rows):
    sums=lambda k:sum(float(r[k])for r in rows)
    return {k:sums(k)for k in ['N','within','loss','onsite','exposed_exits','D','A','gpu','network','wait_sum']}
def reported(stats):
    return dict(**stats,T=100*stats['onsite']/stats['exposed_exits'],wait=stats['wait_sum']/stats['N'])
def mixture(z,ref,axes):
    # Greatest nominal coverage supported, using only costs and mask levels.
    best=None
    keys=sorted(z)
    for l,u in zip(keys,keys[1:]):
        lower,upper=0.,1.
        for a in axes:
            d=z[u][a]-z[l][a];c=ref[a]-z[l][a]
            if d==0 and c<0:upper=-1
            elif d>0:upper=min(upper,c/d)
            elif d<0:lower=max(lower,c/d)
        if upper<lower:continue
        best=l,u,upper
    if best is None:return None
    l,u,p=best;agg={k:z[l][k]*(1.-p)+z[u][k]*p for k in z[l]}
    assert all(agg[a]<=ref[a]+1e-6 for a in axes)
    return dict(low=l,high=u,prob_high=p,eligibility=l+(u-l)*p,**reported(agg))
def run():
    with (W/'cost_jobs.csv').open(encoding='utf8')as f:rows=list(csv.DictReader(f))
    idx={}
    for q in rows:
        k=(q['phase'],q['seed'])
        if k not in idx:idx[k]=[]
        idx[k].append(q)
    assert len(idx)==432
    for v in idx.values():
        assert len(v)==len({(q['arm'],q['percent'])for q in v})==8
        assert len({(q['digest'],q['timing'],q['N'])for q in v})==1
    measured=[];projections=[]
    for ph in ['legacy','transfer']:
        points={}
        for a in ['keep','spread']:
            pts={}
            for pc in [0,50,80,100]:
                sub=[q for q in rows if q['phase']==ph and q['arm']==a and int(q['percent'])==pc]
                assert len(sub)==216
                pts[pc]=calc(sub)
                measured.append(dict(phase=ph,arm=a,percent=pc,**reported(pts[pc])))
            points[a]=pts
        assert points['keep'][0]==points['spread'][0]
        for axes in [('gpu',),('network',),('gpu','network')]:
            target=points['keep'][100]
            m=mixture(points['spread'],target,axes)
            if m:
                projections.append(dict(phase=ph,cap='+'.join(axes),**m,delta_T=m['T']-reported(target)['T'],delta_D=m['D']-target['D'],delta_A=m['A']-target['A']))
            else: print(ph,axes,'unattainable')
    write('cost_measured',measured);write('cost_mix',projections)
if __name__=='__main__':run()
