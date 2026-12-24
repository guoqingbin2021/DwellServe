"""Development-only forecast diagnostics; conditional on visible, live nodes."""
from driver import *
def scores(j):
    return {(i,t):p for i,t,*p in read(P/'scores'/f"{j['site']}-{j['day']}.gz")}
def run():
    import csv
    rows=[]
    for j in panel():
        pred=scores(j);b,h=stage(j,'dev',4)
        for t in range(57600,61200,300):
            candidates=[(i,int(u<=t+300)) for i,(_,a,u,_,_)in enumerate(b[3])if a<=t<u]
            for a,fn in [('base',lambda i:h[i,t]),('hist',lambda i:pred[i,t][2]),('decl',lambda i:pred[i,t][0]),('long',lambda i:pred[i,t][1])]:
                pairs=sorted([(fn(i),y) for i,y in candidates],reverse=True)
                n=len(pairs);exits=sum(y for p,y in pairs)
                r=dict(seed=j['seed'],site=j['site'],day=j['day'],t=t,method=a,n=n,exits=exits,loss=sum((p-y)**2 for p,y in pairs),positives=sum(p for p,y in pairs))
                for frac in [10,20,33,50,70]:
                    from itertools import groupby
                    left=frac*n/100;count=0
                    for _,group in groupby(pairs,key=lambda e:e[0]):
                        g=list(group);take=min(len(g),max(0,left));left-=take
                        count+=take*sum(y for p,y in g)/len(g)
                    r['top'+str(frac)]=count
                rows.append(r)
    with (P/'landmark.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('rows',len(rows))
if __name__=='__main__':run()
