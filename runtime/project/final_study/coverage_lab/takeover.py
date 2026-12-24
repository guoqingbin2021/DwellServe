"""Admission guard for the existing controller. The same code wraps Keep and Retire.
Only an already confirmed and currently promotable standby can justify a last-slot hold.
"""
from lease import wrap
def credible(parent):
    Ledger=wrap(parent,'bounded')
    class Witness(Ledger):
        def attach_group(self):
            super().attach_group()
            self.anchors=[]
            self.cancel_void=0
        def evidence(self):
            target=None
            for h in self.live.values():
                if h.leaving or not h.present:continue
                n=self.free(h,True)//12512
                if n>1 or (n and target is not None):return None
                if n:target=h
            if target is None:return None
            for sid in target.sb:
                s=self.S[sid]
                if s.sb!=target.id or s.host==target.id or s.rec is not None or s.ready is not None:continue
                if s.sb_len<=0 or s.sb_len>s.ctx:continue
                if not self.current_cover(target,s):continue
                return [target.id,sid,s.sb_len,s.ctx,self.free(target,True)]
            return None
        def try_admit(self,s):
            old=self.dslease_owner
            if old is not None or (self.now-s.t0>self.W['slo'] and s.id not in self.dslease_reserved_once and self.dslease_trace_room>=1.):
                proof=self.evidence()
                if proof is None:
                    if old is not None:
                        assert old==s.id
                        self.cancel_wait();self.cancel_void+=1
                    # Explicitly bypass only the optional lease. Rest of the FIFO and controller remain live.
                    return super(Ledger,self).try_admit(s)
                n=len(self.dslease_ledger)
                y=super().try_admit(s)
                if len(self.dslease_ledger)>n:
                    assert self.dslease_owner==s.id and not y
                    self.anchors.append([self.now,s.id,self.now-s.t0,*proof])
                return y
            return super().try_admit(s)
        def on_tick(self,a,b):
            v=super().on_tick(a,b)
            if self.dslease_owner is not None and self.admit_q and self.evidence() is None:
                self.cancel_wait();self.cancel_void+=1
                self.drain_admit()
            return v
        def summary(self,*args):
            z=super().summary(*args)
            assert len(self.anchors)==len(self.dslease_ledger)==len(set(v[1] for v in self.anchors))
            for w,d in zip(self.anchors,self.dslease_ledger):
                assert w[0]==d[0] and w[2]>self.W['slo'] and 0<w[5]<=w[6]<=12000 and 12512<=w[7]<25024
            z['policy'].update(witness=self.anchors,early_returns=self.cancel_void)
            return z
    return Witness

