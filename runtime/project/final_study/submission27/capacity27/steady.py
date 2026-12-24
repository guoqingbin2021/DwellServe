from pathlib import Path
import json,sys,hashlib,math,gzip,statistics,os
P=Path(__file__).resolve().parent;O=P.parent/'oracle27'
sys.path.insert(0,str(O))
import supply
mod=supply.mod;base=mod.base;v=mod.v;t=v.t
plan=json.loads((P/'protocol.json').read_bytes())
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def small(jobs):
    return [j for site in sorted(set(j['site']for _,j in jobs)) for j in sorted((j for _,j in jobs if j['site']==site),key=lambda j:sha('resource27|'+site+'|'+j['day']))[:12]]
def thin(j,b,k):
    x=list(b);a=b[7];n=(len(a)*k+4)//8
    keep=sorted(sorted(range(len(a)),key=lambda i:sha(f"cap27|{j['seed']}|{i}"))[:n])
    x[7]=[a[i]for i in keep];x[-1]=t.wl.fingerprint([x[3],x[7]])
    if k==8:assert x[-1]==b[-1]
    return x,keep
def workers(b):
    l=b[6]['m0'];r=b[6]['m1']
    return sum(max(0,min(d,r)-max(a,l))for g,a,d,m,u in b[3])/(r-l)
def stablehosts(b,c):
    x=list(b);w=x[6];hh=sorted(b[3],key=lambda h:abs(h[1]-w['m0']))
    x[3]=[(g,min(a,w['m0']-60),w['t_end']+i+30,m,u)for i,(g,a,dep,m,u) in enumerate(hh[:c])]
    assert len(x[3])==c
    x[-1]=t.wl.fingerprint([x[3],x[7]])
    return x
def solo(sim):
    out={}
    for sid,s in sim.S.items():
        pos=0
        for k,(x,o,tg,reset,tool) in enumerate(s.calls):
            if reset:pos=0
            out[sid,k]=sim.g.t_replay(x,pos)
            pos+=x+o
    return out
def stats(sim):
    alone=solo(sim);q=sim.wait
    assert len(q)==len(sim.S) and len(sim.calls)==len(alone)==len(sim.index)
    times=[];bad=set();extra=0;seen=set();fastlate=0
    for key,idx in sim.index.items():
        tm,_,tt,aff,st,sid=sim.calls[idx]
        assert key[0]==sid and idx not in seen
        seen.add(idx);times.append(tt+st)
        if tt+st>1:
            bad.add(sid)
            if alone[key]<=1:extra+=1
            if tm<sim.W['m1']:fastlate+=1
    ws=list(q.values())
    return dict(N=len(q),turns=len(alone),solo_late=sum(x>1 for x in alone.values()),late=sum(x>1 for x in times),
                at_risk=extra,A_drain=len(bad),window_late=fastlate,wait=sum(ws),wait1=sum(x>1 for x in ws),wait0=sum(x>1e-8 for x in ws),
                wait99=statistics.quantiles(ws,n=100,method='inclusive')[98],peak=sim.peak,completed=sum(s.state=='done' for s in sim.S.values()))
def constant(j,b,c):
    x=stablehosts(b,c)
    with t.patch.object(t.decision,'scores',lambda seed:{}):
        class Fixed(mod.make(j,'prior','online')):
            def p(self,h):return 0.
            def price(self,s,end):return math.inf
            def optimise(self):return
        sim=t.d.runone(j,x,'base.full',Fixed,truncate=x[6]['t_end'])
    assert not sim.exits and not sim.gpu_us and not sim.wire and not sim.mass and not sim.gpu_rec and not sim.gpu_sb
    assert len(sim.live)==c and sim.peak<=26000
    return dict(nodes=c,fleet_dig=x[-1],**stats(sim))
def one(args):
    j,folder,tag=args
    f=P/folder/(str(j['seed'])+'.gz')
    if f.exists():
        assert v.getfile(f)['tag']==tag;return
    b,h=mod.fresh(j);r=workers(b);rows=[];old=set()
    for k in plan['loads']:
        x,idx=thin(j,b,k)
        assert old.issubset(idx);old=set(idx)
        lo,hi=math.floor(r),math.ceil(r);low=constant(j,x,lo)
        up=constant(j,x,hi) if lo!=hi else low
        assert low['turns']==up['turns'] and low['solo_late']==up['solo_late']
        rows.append(dict(k=k,digest=x[-1],idx=idx,floor=low,ceil=up))
    v.emit(f,dict(tag=tag,job=j,digest=b[-1],mean=r,rows=rows))
def run(folder,n):
    jobs=base.tasks('panel');short=small(jobs);q=P/folder;q.mkdir(exist_ok=True)
    js=[j for ph,j in jobs] if folder=='steady' else short[:1]+short[12:13]+short[24:25]
    lock=q/'lock.json'
    v.stable(lock,dict(jobs=js,panel=short,sources={f:v.digest(P/f)for f in ('protocol.json','steady.py')},prior=v.digest(O/'full'/'lock.json')))
    args=[(j,folder,v.digest(lock)) for j in js]
    if n==1:
        for a in args:one(a)
    else:v.pool(one,args,n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
