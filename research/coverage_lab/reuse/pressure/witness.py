"""Replicate each event in two separate traces with one release and one recipient veto."""
from matched_pressure import *
def probe(phase,j,arm,b,p,ref,old,q,creator,variant):
    idx,h,sid,k,prefix,state,v,promo,within,at,hold=q
    order=old['orders'][idx]
    assert order[3]==sid and order[8]!=sid and order[9]<=order[0]
    patcher=(lambda parent:retained(parent,old,idx,q)) if variant=='source' else (lambda parent:intervene(parent,order))
    x,z=schedule(phase,j,arm,b,p,ref,creator,patcher)
    if variant=='source':
        info=z['kept']
        _,_,ntr,nord=info['start']
        assert x['trace'][:ntr]==old['trace'][:ntr] and x['orders'][:nord]==old['orders'][:nord] and nord<=idx
    else:
        assert old['orders'][:idx]==x['orders'][:idx]
        info=z['censored'];assert info>0
    candidates=[r for e in z['exits_detail']if e['host']==h for r in e['loss'] if r['sid']==sid and r['k']==k]
    assert len(candidates)<=1
    alt=None
    if candidates:
        y=candidates[0]
        assert abs(y['fault_t']-at)<1e-7
        alt=[y['at_loss'],int(y['usable']),int(y['promoted']),int(y['within']),y['prefix'],y['ready'],y['fault_t']]
    return dict(result=alt,info=info,D=z['D'],A=z['A'],digest=x['row']['digest'],timing=x['row']['timing_digest'])
def witnesses(cell,creator):
    phase,j,arm=cell
    target=path(phase,arm+'_trials',j)
    if target.exists():return
    old=getfile(path(phase,arm,j))
    if not old['lost']:return
    b,p,ref=setup(j,phase)
    dump=[]
    for q in old['lost']:
        parts={w:probe(phase,j,arm,b,p,ref,old,q,creator,w)for w in ['source','recipient']}
        dump.append(dict(loss=q,order=old['orders'][q[0]],**parts))
    emit(target,dump)
def check(cell):witnesses(cell,model)
def config(arm):
    tasks=[]
    for phase,j in jobs_for('all'):
        f=path(phase,arm,j);assert f.exists()
        (R/(phase+'_'+arm+'_trials')).mkdir(exist_ok=True)
        if getfile(f)['lost']:tasks.append((phase,j,arm))
    return tasks
if __name__=='__main__':
    work=config('spread')
    write(R/'upstream-plan.json',dict(algorithm='spread',tasks=[[p,j['seed']]for p,j,a in work],code=t.sha(R/'witness.py'),claim='All uses linked to a loss, including failed paths. Delayed first source and vetoed last dependent transfer separately. Compare identical source, session, call, clock, state and confirmed coverage. Report opposite cases, and distinguish missing commitment and actual matched physical shortage.'))
    pool(check,work,14)
