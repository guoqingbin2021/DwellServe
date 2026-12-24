"""Lossless compression of the certified session/destination menu."""
from collections import defaultdict
from frontier import audit
from scheduler import require


def pack(groups,cap):
    W,M,C=cap
    kept=[]
    fixed=defaultdict(list)
    ids=set()
    for group in groups:
        if not group:continue
        sid=group[0].sid
        require(sid not in ids and all(b.sid==sid for b in group),"session repeated")
        ids.add(sid)
        row=[b for b in group if b.value and b.work<=W and b.mem<=M and b.new<=C]
        if not row:continue
        if len({b.dest for b in row})==1:
            fixed[row[0].dest].extend(row)
        else:kept.append(row)
    # Each session with a singleton domain occurs only here. At most one
    # member of the union can be placed on that destination.
    kept+=list(fixed.values())
    def bound(k):
        ratio=0;den=1
        per_host={}
        per_job=0
        for row in kept:
            per_job+=max(getattr(b,k) for b in row)
            for b in row:
                cost=getattr(b,k)
                per_host[b.dest]=max(cost,per_host.get(b.dest,0))
                if cost*den>ratio*b.work:ratio,den=cost,b.work
        return min(per_job,sum(per_host.values()),W*ratio//den)
    loose_m=bound("mem")<=M
    loose_c=bound("new")<=C
    # Process components with high overlap first, forgetting a device at its
    # last use. Delay independent rows to avoid cloning their entire frontiers.
    need=defaultdict(int)
    for row in kept:
        for h in {b.dest for b in row}:need[h]+=1
    sets=[{b.dest for b in row}for row in kept]
    frontier=set()
    order=[]
    todo=set(range(len(kept)))
    while todo:
        def priority(i):
            live=sets[i]
            links=len(frontier&live)
            fresh=sum(h not in frontier and need[h]>1 for h in live)
            return (-links,-sum(need[h] for h in live if need[h]>1),fresh,i)
        i=min(todo,key=priority)
        todo.remove(i)
        mask=0
        for h in sorted(sets[i]):
            need[h]-=1
            if need[h]:frontier.add(h)
            else:frontier.discard(h)
        for h in frontier:mask|=1<<h
        order.append((kept[i],mask))
    return order,loose_m,loose_c


def compressed(groups,cap,future,scale,limit=160000):
    W,M,C=cap
    order,loose_m,loose_c=pack(groups,cap)
    # For active M or C keep distinct labels. Drops are legal only when
    # the relaxed upper bound covers every feasible assignment.
    if not (loose_m and loose_c):return None,0,"binding"
    rows=[sorted((b for b in row if b.work<=W and b.mem<=M and b.new<=C and b.value>0),
                 key=lambda b:(-b.value,b.work,b.dest,b.end)) for row in groups]
    rows=sorted((row for row in rows if row),key=lambda r:(-r[0].value,r[0].sid))
    radix=1+max((len(r) for r in rows),default=0)
    tie={b:(len(row)-j)*radix**(len(rows)-i-1)
         for i,row in enumerate(rows) for j,b in enumerate(row)}
    start={0:[(0,0,0,0,())]}
    n=0
    for row,mask in order:
        out=defaultdict(dict)
        for used,labels in start.items():
            for b in [None]+row:
                if b is None:
                    cost=mem=value=bit=0
                else:
                    bit=1<<b.dest
                    if used&bit:continue
                    cost,mem,value=b.work,b.mem,b.value
                dest=out[(used|bit)&mask]
                n+=len(labels)
                if n>limit:return None,n,"limit"
                for w,m,v,rank,path in labels:
                    new=w+cost
                    if new>W:break
                    current=dest.get(new)
                    rank1=rank+(tie[b] if b is not None else 0)
                    if current is None or (v+value,-m-mem,rank1)>(current[1],-current[0],current[2]):
                        dest[new]=(m+mem,v+value,rank1,path+(b,) if b is not None else path)
        start={}
        for key,data in out.items():
            best=-1
            entries=[]
            for cost,(size,z,rank,path) in sorted(data.items()):
                if z>best:
                    entries.append((cost,size,z,rank,path))
                    best=z
            if entries:start[key]=entries
    highest=None
    winner=()
    for w,m,z,rank,path in start[0]:
        score=(z+float(future[min(len(future)-1,(W-w)//scale)]),-w,-m)
        if highest is None or (score,rank)>(highest,priority):
            priority=rank
            highest=score
            winner=tuple(sorted(path,key=lambda b:-tie[b]))
    require(highest==audit(winner,groups,cap,future,scale),"invalid compressed optimum")
    return (winner,highest),n,"exact"

