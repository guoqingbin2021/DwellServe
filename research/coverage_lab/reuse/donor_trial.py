"""Matched upstream intervention. Keep first still contributing cache through the
observed borrow time only. No change to the later scan, normal eviction or dispatch."""
from solve import *
def retained(parent,old,idx,q):
    order=old['orders'][idx]
    at,recipient,src,sid,k,end,paid,left,donor,retired=order[:10]
    assert donor!=sid and retired<=at and q[9]>=at
    class Intervention(parent):
        def attach_group(self):
            super().attach_group()
            self.retained=None;self.dropped=None;self.hits=0
            self.confirmed_order=False;self.possibilities=[]
        def drop_sb(self,s):
            if s.id==donor and self.retained is not None and self.dropped is None and s.sb==recipient and self.relinquish!=s.id:
                self.dropped=self.now
            return super().drop_sb(s)
        def reclaim(self,s):
            if s.id==donor and s.sb==recipient and self.dropped is None and retired<=self.now<=at:
                if self.retained is None:
                    assert self.now==retired
                    assert self.policy_trace==old['trace'][:len(self.policy_trace)]
                    assert self.paid_log==old['orders'][:len(self.paid_log)]
                    self.retained=[self.now,self.H[recipient].sb[donor],len(self.policy_trace),len(self.paid_log)]
                if self.scoring():
                    self.effort['released']-=1
                    self.effort['released_slots']-=self.H[recipient].sb[donor]
                self.hits+=1
                return
            return super().reclaim(s)
        def note_state(self,s,p):
            if self.now==at and s.id==sid and s.k==k and s.host==src and p==end:
                h=self.H[recipient]
                v=[self.free(h,False),h.sb.get(sid,0),h.sb.get(donor,0),int(h.present and not h.leaving)]
                if v not in self.possibilities:self.possibilities.append(v)
        def hosts(self,s,p):
            self.note_state(s,p)
            yield from super().hosts(s,p)
        def depth(self,s,h):
            p=super().depth(s,h)
            self.note_state(s,p)
            return p
        def commit(self,s,h,p):
            self.note_state(s,p)
            res=super().commit(s,h,p)
            if res and self.now==at and h.id==recipient and s.id==sid and s.k==k and p==end and s.host==src:
                self.confirmed_order=True
            return res
        def summary(self,*args):
            z=super().summary(*args)
            assert self.retained is not None and self.hits>=1
            z['kept']=dict(start=self.retained,eviction=self.dropped,interventions=self.hits,
                           matched_commit=self.confirmed_order,seen=self.possibilities)
            return z
    return Intervention
def job(tup):
    phase,arm,j=tup
    path=HERE/('donors_'+phase+'_'+arm)/(str(j['seed'])+'.gz')
    if path.exists():return
    old=getfile(HERE/(phase+'_'+arm)/path.name)
    b,p,ref=setup(j,phase)
    out=[]
    for q in old['lost']:
        idx,h,sid,k,prefix,state,v,promo,within,at,hold=q
        x,z=simulation(j,b,p,ref,phase,'donor',lambda policy:retained(create(policy,arm),old,idx,q))
        item=z['kept']
        _,_,ntr,nord=item['start']
        assert x['trace'][:ntr]==old['trace'][:ntr] and x['orders'][:nord]==old['orders'][:nord]
        assert nord<=idx
        candidates=[r for e in z['exits_detail'] if e['host']==h for r in e['loss'] if r['sid']==sid and r['k']==k]
        assert len(candidates)<=1
        alt=None
        if candidates:
            y=candidates[0]
            assert abs(y['fault_t']-at)<1e-7
            alt=[y['at_loss'],int(y['usable']),int(y['promoted']),int(y['within']),y['prefix'],y['ready'],y['fault_t']]
        out.append(dict(seed=j['seed'],arm=arm,order=old['orders'][idx],loss=q,keep=alt,record=item,
                        input_digest=x['row']['digest'],timing_digest=x['row']['timing_digest'],D=z['D'],A=z['A']))
    assert out
    emit(path,out)
if __name__=='__main__':
    todo=[];count=0
    for phase in ('legacy','transfer'):
        for arm in ('zero','reuse'):
            (HERE/('donors_'+phase+'_'+arm)).mkdir(exist_ok=True)
            for j in roster(phase):
                old=getfile(HERE/(phase+'_'+arm)/(str(j['seed'])+'.gz'))
                if old['lost']:
                    todo.append((phase,arm,j))
                    count+=len(old['lost'])
    assert count==229
    plan=dict(count=count,code=t.sha(Path(__file__)),solver=t.sha(HERE/'solve.py'),
              tasks=[[p,a,j['seed']]for p,a,j in todo],
              rule='All tracked losses for zero and reuse. Disable proactive retirement of the first donor at the original receiver through the observed application only. Ordinary drop and eviction allowed. Report exposure or state changes and incomplete commitments, like the receiver intervention. Intersection requires both interventions to miss when factual was timely. Descriptive post hoc only.')
    dest=HERE/'donor-plan.json'
    if dest.exists():assert plan==json.loads(dest.read_bytes())
    else:write(dest,plan)
    pool(job,todo,int(sys.argv[1]))

