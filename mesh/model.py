"""Discrete snapshots of a pool. Records are lengths; no KV payload is inferred from them."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,itertools,random
from backup import Receiver,allocate,discardable,serial_gap
P=Path(__file__).resolve().parent
cfg=json.loads((P/'plan.json').read_bytes())
W=cfg['workers']; CAP=cfg['cap']; SLOT=cfg['slot']; STEP=cfg['step_ns']
for k,h in cfg['data'].items():assert hashlib.sha256((P/k).read_bytes()).hexdigest()==h
def cases():
    return itertools.product(cfg['nodes'],cfg['occupancy'],cfg['scenarios'])
def event_shards():
    result=[[] for _ in range(W)]
    for index,arm,events in json.loads((P/'exits.json').read_bytes()):
        result[index%W].append([index,arm,events])
    return result
def audit(index,rows):
    totals=defaultdict(lambda:[0]*9)
    for key,arm,events in rows:
        assert key%W==index
        t=totals[arm];t[0]+=1
        for lost,ontime in events:
            assert 0<=ontime<=lost<=2
            t[1]+=1;t[2]+=lost>0;t[3]+=lost;t[4]+=ontime
            if lost:t[5]+=2*ontime//lost
            if lost==2:t[6]+=1;t[7]+=ontime
            t[8]+=lost>0 and ontime==lost
    return dict(totals)
def aggregate(parts):
    arms=sorted(parts[0])
    assert all(sorted(p)==arms for p in parts)
    return {arm:[sum(x)for x in zip(*(p[arm]for p in parts))]for arm in arms}
def prepare(nodes,occupancy,scenario):
    assert nodes%W==0 and scenario in cfg['scenarios']and 50<=occupancy<=100
    bank=json.loads((P/'interrupts.json').read_bytes())
    # The same first primary is offered at each node across all three occupancies.
    order=list(range(nodes))
    random.Random(cfg['seed']+nodes).shuffle(order)
    extra=set(order[:nodes*occupancy//50-nodes])
    prim=[1+int(i in extra)for i in range(nodes)]
    loads=[0]*nodes;copies=[[]for _ in range(nodes)];counts=[Counter()for _ in range(nodes)]
    rows=Counter()
    total=0;limit=nodes*CAP*cfg['allowance_pct']//100
    offers=[(i,b) for i in range(nodes)for b in range(prim[i])]
    rng=random.Random(cfg['seed']+1)
    mapping=[rng.randrange(len(bank))for i in range(nodes*2)]
    random.Random(cfg['seed']+nodes+7).shuffle(offers)
    for src,b in offers:
        sid=2*src+b
        p,n,u,v,slack,hold=bank[mapping[sid]]
        # A suffix cannot fill a hole in the prompt. Complete is a hypothetical preloaded control.
        prefix=(u+(v if u==p else 0))if scenario=='recorded' else p+n
        rows['calls']+=1
        if not prefix:rows['empty']+=1;continue
        size=prefix+cfg['margin']
        if total+size>limit:rows['pool_denied']+=1;continue
        opts=[]
        for offset in (1,3,7):
            h=(src+offset)%nodes
            assert h%W!=src%W
            after=CAP-prim[h]*SLOT
            if after//SLOT<1 or after-loads[h]<size:continue
            opts.append(Receiver(h,after-loads[h],len(copies[h]),after//SLOT,counts[h][src],prim[h],0.,0.))
        item=allocate(opts,size)
        if item is None:rows['local_denied']+=1;continue
        h=item.node
        copies[h].append([sid,p,n,prefix,slack,hold])
        loads[h]+=size;counts[h][src]+=1;total+=size
        rows['accepted']+=1
    assert total==sum(loads)<=limit
    assert rows['calls']==sum(prim)==sum(rows[k]for k in ['empty','local_denied','pool_denied','accepted'])
    rows['stored']=total
    out=[[[i,prim[i],copies[i]]for i in range(k,nodes,W)]for k in range(W)]
    return dict(rows),out
def check_local(shard,nodes,packet,copies=1):
    assert [r[0]for r in packet]==list(range(shard,nodes,W*copies))
    seen=set();peak=0;stored=0
    primaries=[];placements=[]
    # One counter per independent source-shard failure, with the same initial receiver state.
    against=[[0]*5 for i in range(W)]
    for h,num,items in packet:
        assert 1<=num<=2
        primaries.extend(2*h+i for i in range(num))
        mem=sum(s[3]+cfg['margin'] for s in items)
        assert num*SLOT+mem<=CAP
        peak=max(peak,num*SLOT+mem);stored+=mem
        groups=defaultdict(list)
        for sid,p,n,depth,slack,hold in items:
            src=sid//2;g=src%W
            assert g!=shard%W and sid not in seen and 0<depth<=p+n<=12000
            seen.add(sid)
            spans=[(p,p+n)]
            gap=serial_gap(spans,depth,p+n)
            expired=discardable(spans,depth,p+n,STEP/1e9,1.,active=True,busy=False)
            assert expired==(gap*STEP>10**9)
            # Lower bound on replay time, ignores missing input cost, transfer and other foreground work.
            fits=slack>=hold+gap*STEP
            a=against[g]
            a[0]+=1;a[1]+=expired;a[2]+=fits
            groups[g].append((not fits,slack-hold,sid))
            placements.append(sid)
        for g,queue in groups.items():
            free=(CAP-num*SLOT)//SLOT
            picked=sorted(queue)[:free]
            against[g][3]+=len(picked);against[g][4]+=sum(not x[0] for x in picked)
    return dict(peak=peak,stored=stored,primaries=primaries,placements=placements,against=against,hosts=len(packet))
def combine(nodes,baseline,states):
    assert len(states)==W and sum(t['hosts'] for t in states)==nodes
    assert sum(t['stored'] for t in states)==baseline['stored']
    ps=[i for t in states for i in t['primaries']];bs=[i for t in states for i in t['placements']]
    assert len(set(ps))==len(ps)==baseline['calls']and len(set(bs))==len(bs)==baseline.get('accepted',0)
    assert set(bs)<=set(ps)
    lost=[len(t['primaries'])for t in states]
    groups=[[sum(state['against'][g][i]for state in states)for i in range(5)]for g in range(W)]
    assert all(0<=f<=c<=z<=lost[g]and f<=b<=z and 0<=d<=z for g,(z,d,b,c,f) in enumerate(groups))
    totals=[sum(x)for x in zip(*groups)]
    assert totals[0]==len(bs)
    return dict(**baseline,peak=max(t['peak']for t in states),expired=totals[1],fits_floor=totals[2],slots=totals[3],fits_and_slot=totals[4],lost0=lost[0],protected0=groups[0][0],slot0=groups[0][3],floor_slot0=groups[0][4])
def reference():
    stats=aggregate([audit(i,c)for i,c in enumerate(event_shards())])
    cases_out=[]
    for n,load,scenario in cases():
        base,parts=prepare(n,load,scenario)
        result=combine(n,base,[check_local(i,n,p)for i,p in enumerate(parts)])
        cases_out.append(dict(nodes=n,occupancy=load,scenario=scenario,**result))
    return dict(audit=stats,grid=cases_out)
if __name__=='__main__':
    out=reference()
    print(json.dumps(out,separators=(',',':')))

