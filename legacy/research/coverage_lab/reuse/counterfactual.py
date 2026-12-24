"""Single-request interventions on every materialized local reuse loss, including the failures.
Deny the last locally dependent allocation at that exact (clock,worker,session,call,end).
Other receivers, subsequent attempts and later scheduler actions remain available.
"""
from run_layer import *
def intervene(parent,order):
    at,receiver,src,sid,k,end,paid,left,donor,retired=order[:10]
    assert 0<paid<=left and sid!=donor and retired<=at
    class Without(parent):
        def attach_group(self):
            super().attach_group()
            self.censored=0
        def denied(self,s,h,p):
            if self.now!=at or h.id!=receiver or s.id!=sid or s.k!=k or p!=end:return False
            assert s.host==src and not s.sb_busy
            delta=p+512-h.sb.get(sid,0)
            assert delta>0 and self.free(h,False)-delta==left-paid
            assert delta>self.free(h,False)-left
            self.censored+=1
            return True
        def hosts(self,s,p):
            for h in super().hosts(s,p):
                if not self.denied(s,h,p):yield h
        def depth(self,s,h):
            p=super().depth(s,h)
            if self.denied(s,h,p):return s.sb_len
            return p
        def summary(self,*args):
            z=super().summary(*args)
            assert self.censored>0,order
            z['censored']=self.censored
            return z
    return Without
def cf_job(item):
    j,phase,name,source,producer=item
    old=getfile(source)
    todo=old['lost']
    assert todo
    target=HERE/('pairs_'+phase+'_'+name)/source.name
    if target.exists():return
    b,p,ref=setup(j,phase)
    output=[]
    for q in todo:
        idx,h,sid,k,prefix,state,viable,promoted,within,fault,hold=q
        order=old['orders'][idx]
        assert order[3]==sid
        x,z=simulation(j,b,p,ref,phase,'deny',lambda policy:intervene(producer(policy,name),order))
        assert old['orders'][:idx]==x['orders'][:idx],(j,name,idx)
        candidates=[r for e in z['exits_detail']if e['host']==h for r in e['loss'] if r['sid']==sid and r['k']==k]
        assert len(candidates)<=1
        outcome=None
        if candidates:
            y=candidates[0]
            assert abs(y['fault_t']-fault)<1e-7
            outcome=[y['at_loss'],int(y['usable']),int(y['promoted']),int(y['within']),y['prefix'],y['ready']]
        output.append(dict(seed=j['seed'],arm=name,order=order,loss=q,without=outcome,vetoes=z['censored'],D=z['D'],A=z['A']))
    emit(target,output)
def calibrated(policy,name):
    if name=='retire':return tracked(wrap(policy('retire'),name))
    if name in ('local','area','fixed'):return tested(policy,name)
    from solve import create
    return create(policy,name)
def tasks(phase,names):
    todo=[]
    for name in names:
        (HERE/('pairs_'+phase+'_'+name)).mkdir(exist_ok=True)
        for j in roster(phase):
            f=HERE/(phase+'_'+name)/(str(j['seed'])+'.gz')
            if getfile(f)['lost']:todo.append((j,phase,name,f,calibrated))
    return todo
def show(phase,name):
    out=Counter()
    for f in (HERE/('pairs_'+phase+'_'+name)).glob('*.gz'):
        for v in getfile(f):
            order=v['order'];q=v['loss'];alt=v['without']
            out['loss']+=1
            if q[4]<order[5]:out['unfinished']+=1;continue
            if not alt:out['changed']+=1;continue
            if q[5]!=alt[0]:out['state_changed']+=1;continue
            out['same']+=1
            if q[8] and not alt[3]:out['gain']+=1
            if not q[8] and alt[3]:out['harm']+=1
            if q[8] and alt[3]:out['still_on_time']+=1
    print(phase,name,out,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    arms=sys.argv[2].split(',')
    if sys.argv[3]!='report':
        td=tasks(phase,arms)
        pool(cf_job,td,int(sys.argv[3]))
    for a in arms:show(phase,a)

