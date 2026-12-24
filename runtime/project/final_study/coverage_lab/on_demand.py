"""Admission-side fix. Do not withhold the last seat on speculation.
Allow a real offer on a committed input that was blocked at enqueue, before
the last promotion slot disappears. No unbound, mid-generation streaming.
"""
from takeover_window import one_scan
from lease import admit_plan

def gate(state,can_issue):
    if state in ('confirmed','building'):return 'hold'
    if state in ('empty','unusable') and can_issue:return 'attempt'
    return 'admit'

def on_demand(parent):
    Window=one_scan(parent)
    Ledger=Window.__base__
    class Demand(Window):
        def attach_group(self):
            super().attach_group()
            self.demand=[]
        def issue_known(self):
            # Only the current worker queue, not a lookahead at upcoming requests.
            choices=[]
            for h in self.live.values():
                if not h.present or h.leaving:continue
                for job in ([h.run] if h.run is not None else [])+list(h.q):
                    if job.kind!='call':continue
                    s=self.S[job.sid]
                    if s.state!='queued' or s.host!=h.id or s.sb is not None:continue
                    if s.sb_busy or s.rec is not None or s.ready is not None:continue
                    if job.p0!=s.ctx or job.n!=s.calls[s.k][0]:continue
                    end=job.p0+job.n
                    if 0<end<=self.W['agent_ctx_cap']:choices.append((end,s.id,h))
            if not choices:return None
            mem,work,credit=self.inputs()
            if not credit:return None
            for end,sid,h in sorted(choices,key=lambda q:q[:2]):
                s=self.S[sid]
                assert s.sb_len==0
                if end+512>mem or self.price(s,end)>work:continue
                start=s.ctx
                try:
                    s.ctx=end
                    dest=next((r for r in self.hosts(s,end)if r.id!=h.id and
                               self.free(r,True)>=12512 and (self.site!='synthetic'or r.gar!=h.gar)),None)
                    if dest is not None and self.commit(s,dest,end):
                        assert s.sb_busy and s.sb==dest.id and s.id in self.op
                        return (s.id,h.id,dest.id,start,end)
                finally:s.ctx=start
            return None
        def try_admit(self,s):
            if self.dslease_owner is not None:return super().try_admit(s)
            def ordinary():return super(Ledger,self).try_admit(s)
            if not admit_plan(1,self.now-s.t0>self.W['slo'],len(self.live)<2 or not self.active,
                              s.id in self.dslease_reserved_once,self.dslease_trace_room):return ordinary()
            if any(k=='rec' for k,_ in self.admit_q):return ordinary()
            initial=self.status()
            action=gate(initial,True)
            if action=='admit':return ordinary()
            job=None
            if action=='attempt':
                job=self.issue_known()
                if job is None:
                    self.dsg_c['no_commit_bypass']+=1
                    return ordinary()
            epoch=self.dslease_serialno
            y=super().try_admit(s)
            assert not y and self.dslease_serialno==epoch+1
            assert self.dsg_rows[-1][3]in ('building','confirmed')
            self.demand.append((self.now,s.id,initial,job))
            return y
        def summary(self,*args):
            z=super().summary(*args)
            assert len(self.demand)==len(self.dsg_rows)
            z['policy']['demand']=self.demand
            return z
    return Demand
