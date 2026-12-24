"""Bounded event batching: stop service immediately; only postpone the recovery decision."""
from policy_run import *
from recovery_holdout import SOLVE
from recovery_skew import stagger,raw
from unittest.mock import patch
import admission,policy_run,protect_run
from math import nextafter
class Window(Recovery):
    delay=.005
    def attach_group(self):
        self.pending=[];self.waiting=set();self.route=None;self.dispatch=[]
        self.deferred={};self.deadline=None
        # Keep the engine's physical freeze at tied failures. No view of future departures.
    def on_hdep(self,hid,arg):
        return super(Recovery,self).on_hdep(hid,arg)
    def session_lost(self,s,h):
        require(s.id not in self.deferred and s.host==h.id and h.gone,'duplicate deferred loss')
        assert s.state in ('gen','intr','queued','think') and s.k<len(s.calls)
        original=s.state
        if s.state=='gen':
            # Copy the engine's interruption transition at loss, not at dispatch. Native
            # gend is now inert. Native session_lost increments epoch once at dispatch.
            frac=min(1.,(self.now-s.gen_start)/max(1.e-9,s.gen_end-s.gen_start))
            done=int(frac*s.gen_o)
            assert 0<=done<=s.gen_o
            s.ctx+=done
            s.o_rem=s.gen_o-done
            s.state='intr'
            s.stall_t=self.now
        if not self.pending:
            end=self.now+self.delay
            if self.scoring():end=min(end,nextafter(self.W['m1'],-float('inf')))
            self.deadline=end
            self.push(end,'window_close',None)
        assert self.now<=self.deadline
        self.deferred[s.id]=(self.now,original,s.k,s.ctx)
        self.pending.append((s,h))
    def on_call(self,sid,ep):
        if sid not in self.deferred:return super().on_call(sid,ep)
        s=self.S[sid]
        require(s.state=='think' and not s.pend,'unexpected call during hold')
        self.demands.add((sid,s.k))
        s.call_t=self.now
        s.pend=True
        self.c['arrived_in_hold']+=1
        if s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None:
            s.ctx=s.kv=0
            self.drop_sb(s)
            self.c['reset_in_hold']+=1
    def on_window_close(self,a,b):
        assert self.now==self.deadline and self.pending and len(self.pending)==len(self.deferred)
        self.deadline=None
        batch=list(self.pending)
        for s,h in batch:
            t,state,k,ctx=self.deferred[s.id]
            assert h.gone and s.host==h.id and s.k==k and s.ctx<=ctx
            if state=='gen':assert s.stall_t==t and s.state=='intr' and s.ctx==ctx
            assert 0<=self.now-t<=self.delay+1e-9
        if len(batch)>1:self.flush()
        else:
            s,h=self.pending.pop()
            super(Recovery,self).session_lost(s,h)
        self.c['batches_with_wait']+=1
        self.c['multi_origin']+=int(len({h.id for s,h in batch})>1)
        for s,h in batch:
            t,state,k,ctx=self.deferred.pop(s.id)
            if not self.scoring():continue
            ex=self.exits[h.id]
            rec,=[x for x in ex['loss'] if x['sid']==s.id]
            assert ex['t']==t and rec['t']==self.now and rec['k']==k
            # Keep dispatch time t for matching audits. Record actual loss separately.
            rec.update(fault_t=t,at_loss=state,hold=self.now-t)
            self.c['held_losses']+=1
            self.c['wait_us']+=round((self.now-t)*1e6)
            self.c['gen_interrupted']+=int(state=='gen')
    def summary(self,*args):
        assert not self.deferred and self.deadline is None
        for ex in self.exits.values():
            for z in ex['loss']:
                assert z['ready'] is not None and z['ready']>=0
                z['ready']+=z['hold']
                assert z['ready']>=z['hold']
        return super().summary(*args)
def apply(j,pack,a,measured=True,truncate=None,perturb=False):
    assert measured
    wait=a.startswith('wait_')
    route=a.removeprefix('wait_')
    with patch.object(policy_run,'Recovery',Window if wait else Recovery),patch.object(admission,'assignment',SOLVE[route]):
        r=evaluate(j,pack,'matched_bound',0.,truncate,perturb)
    if truncate is None:r['arm']=a
    return r
def inputs(j):
    return stagger(j)if j.get('group_size')==4 else raw(j)
def case_list():
    panel=lambda n:json.loads((HERE/'runs'/n/'plan.json').read_bytes())['jobs']
    return [j for j in panel('recovery_holdout')if j['group_size']!=2]+[j for p in ['retention_eval','urgent_eval']for j in panel(p)if j['domain']=='trace']
protect_run.simulate=apply
protect_run.prepare=inputs
if __name__=='__main__':
    protect_run.run('window_check',case_list(),['matched_bound','wait_matched_bound','wait_edge_greedy','wait_augment'],'calibrated',
        """Engineering check only. 5ms timer from first affected session, not renewed. Known offsets 0/1/2/3ms for 160 skewed group4, no perturbation for 64 single schedules and all 144 trace jobs. D/A differences paired by seed; charges generation halt and original call timestamps. New window chosen after observing the skew failure, no claim of independent validation. Compare exact vs both equally delayed controls and instant exact. 30000 resamples within panels and synthetic regimes, 6 joint sensitivity bands within each group. Detection remains instantaneous. No cloud.""",
        ['window_recovery.py','recovery_holdout.py','recovery_skew.py','check_recovery.py']+['runs/'+tag+'/plan.json'for tag in ['recovery_holdout','recovery_skew','retention_eval','urgent_eval']])

