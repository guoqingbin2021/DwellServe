"""Exact completion on reduced masks. Limit means reject, never certify."""
from collections import defaultdict
from scheduler import require


def exact(groups,resources,future,scale,limit=250000):
    W,M,C=resources
    # A worker which no later session can use may be removed from the mask.
    suffix=[0]*(len(groups)+1)
    for i in reversed(range(len(groups))):
        suffix[i]=suffix[i+1]
        for b in groups[i]:
            suffix[i]|=1<<b.dest
    labels={(0,0):[(0,0,0,())]}
    visits=0
    for i,row in enumerate(groups):
        keep=suffix[i+1]
        next_rows=defaultdict(dict)
        for (used,c),points in labels.items():
            for w,m,z,path in points:
                for b in [None]+row:
                    visits+=1
                    if visits>limit:
                        return None,visits
                    if b is None:
                        key=(used&keep,c)
                        a,d,t,seq=w,m,z,path
                    else:
                        if b.value<=0 or used&(1<<b.dest):continue
                        a,d,t=w+b.work,m+b.mem,z+b.value
                        if a>W or d>M or c+b.new>C:continue
                        key=((used|(1<<b.dest))&keep,c+b.new)
                        seq=path+(b,)
                    bucket=next_rows[key]
                    if (a,d) not in bucket or bucket[a,d][0]<t:
                        bucket[a,d]=(t,seq)
        labels={}
        for key,points in next_rows.items():
            # Ascending work and memory, prefix maximum over memory by Fenwick tree.
            rank={m:j+1 for j,m in enumerate(sorted(set(m for w,m in points)))}
            idx=[-1]*(len(rank)+1)
            alive=[]
            for (w,m),(z,path) in sorted(points.items()):
                j=rank[m];old=-1
                while j>0:
                    old=max(old,idx[j])
                    j-=j&-j
                if old>=z:continue
                j=rank[m]
                while j<len(idx):
                    idx[j]=max(idx[j],z)
                    j+=j&-j
                alive.append((w,m,z,path))
            labels[key]=alive
    def value(v):
        w,m,z,_=v
        return (z+float(future[min(len(future)-1,(W-w)//scale)]),-w,-m)
    v=max((p for row in labels.values() for p in row),key=value)
    return (v[3],value(v)),visits


def audit(plan,groups,resources,future,scale):
    W,M,C=resources
    require(len({b.sid for b in plan})==len(plan)==len({b.dest for b in plan}),"conflict")
    menu={b for g in groups for b in g}
    require(all(b in menu for b in plan),"unoffered bid")
    w=sum(b.work for b in plan)
    m=sum(b.mem for b in plan)
    require(w<=W and m<=M and sum(b.new for b in plan)<=C,"quota")
    return sum(b.value for b in plan)+float(future[min(len(future)-1,(W-w)//scale)]),-w,-m

