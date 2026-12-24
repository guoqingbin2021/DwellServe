"""Offline exact min-max relative regret for a stationary edge cost box.
One edge has the SAME time under both paths. Times in integer nanoseconds.
"""
import json,math,bisect,collections
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parents[1]/"v9_3"
def bracket(grid,x):
    if x<grid[0] or x>grid[-1]:raise ValueError("unsupported coordinate")
    i=bisect.bisect_left(grid,x)
    if grid[i]==x:return ((x,1.),)
    f=(x-grid[i-1])/(grid[i]-grid[i-1])
    return ((grid[i-1],1-f),(grid[i],f))

class Table:
    def __init__(self):
        base=HERE/"results/calibration"
        cfg=json.loads((base/"plan.json").read_bytes())
        data=collections.defaultdict(dict)
        self.p,self.sizes=cfg["p"],cfg["n"]
        for x in map(json.loads,(base/"samples.jsonl").read_bytes().splitlines()):
            data[x["p"],x["n"]][x["i"]]=x["s"]*1e9
        self.costs={}
        self.medians={}
        for p in self.p:
            for n in self.sizes:
                vals=sorted(data[p,n].values())
                if len(vals)!=cfg["repetitions"] or min(vals)<=0:raise ValueError("missing observation")
                self.medians[p,n]=vals[len(vals)//2]*1e-9
                self.costs[p,n]=(min(vals),max(vals))
    @lru_cache(maxsize=65536)
    def measured(self,n,p):
        # Projection beyond the longest measured prefix uses the right boundary.
        if n==0:return 0.0  # No tokens for recovery of an empty context.
        p=min(p,self.p[-1])
        return sum(u*w*self.medians[i,j] for i,u in bracket(self.p,p) for j,w in bracket(self.sizes,n))
    @lru_cache(maxsize=131072)
    def cost(self,p,n):
        v=[0.,0.]
        for i,u in bracket(self.p,p):
            for j,w in bracket(self.sizes,n):
                pair=self.costs[i,j]
                for k in (0,1):v[k]+=u*w*pair[k]
        return math.floor(v[0]),math.ceil(v[1])

def path_edges(p,sizes):
    for n in sizes:
        yield (p,n)
        p+=n

def solve(p,N,cost,cap=1024,step=64):
    if N<=0 or cap<step or cap%step:raise ValueError("invalid lattice")
    baseline=[min(cap,N-j)for j in range(0,N,cap)]
    edges=set(path_edges(p,baseline))
    floor=sum(cost(*edge)[0]for edge in edges)
    best={0:(0,0,0,())}
    for j in range(0,N,step):
        u,changed,m,sizes=best[j]
        lengths=list(range(step,min(N-j,cap)+1,step))
        if N-j<=cap and (N-j)%step:lengths.append(N-j)
        for n in lengths:
            edge=(p+j,n)
            diff=int(edge not in edges)
            proposal=(u+cost(*edge)[diff],changed+diff,m+1,sizes+(n,))
            if j+n not in best or proposal<best[j+n]:best[j+n]=proposal
    val,_,_,path=best[N]
    assert val<=floor and sum(path)==N
    return baseline,list(path),val-floor
if __name__=="__main__":
    from itertools import product
    import random
    rng=random.Random(4719)
    for i in range(400):
        n=rng.randint(1,15)
        cap=4
        vals={(p,q):sorted([rng.randint(1,40),rng.randint(1,40)]) for p in range(n)for q in range(1,cap+1)}
        base,sol,gap=solve(0,n,lambda p,q:vals[p,q],cap,2)
        e=set(path_edges(0,base))
        def generate(left):
            if left<=cap:yield [left]
            for u in range(2,min(left-1,cap)+1,2):
                for tail in generate(left-u):yield [u]+tail
        def direct(z):
            x=set(path_edges(0,z))
            return sum(vals[k][1]for k in x-e)-sum(vals[k][0]for k in e-x)
        assert gap==direct(sol)==min(map(direct,generate(n)))
    print("400 independent path enumerations matched")

