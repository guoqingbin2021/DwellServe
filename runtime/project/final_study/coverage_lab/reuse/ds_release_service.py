"""Convert standby capacity into a promotion opportunity. Clock units are KV-position seconds.
No self-funding with hypothetical space. Each live unused release can fund at most its actual area.
"""
SLOT=12512
def dispatch(mode,sole,overdue,active,urgent,unused,claim,balance,period):
    if not (sole and active and not urgent):return 0
    if mode=='local':
        return int(claim or (unused>0 and overdue))
    if mode=='area':
        return int(overdue and balance>=SLOT*period)
    if mode=='bound':
        return int(overdue and claim)
    return 0
def receiver(parent,mode):
    class Protect(parent):
        def attach_group(self):
            super().attach_group()
            self.bank=0
            self.accumulated=0
            self.billed=0
            self.scheduled_until=-1.
            self.last_expiry=None
            self.origin=set()
            self.saved_claims={}
        def account(self,t):
            if mode=='area' and self.dsreuse_when and t>self.now:
                # Use only free space on the same card below the real per-card cap.
                dt=t-self.now
                if dt>0 and self.scoring():
                    idle=0
                    for i in set(self.dsreuse_when.values()):
                        h=self.H[i]
                        self.clear_empty(h)
                        idle+=min(self.free(h,False),sum(q[1]for q in self.dsreuse_unused[i]))
                    add=idle*dt
                    assert add>=0
                    self.bank+=add;self.accumulated+=add
            return super().account(t)
        def on_reuse_end(self,t,b):
            if self.scheduled_until==t:
                self.scheduled_until=-1.
                if self.admit_q:self.drain_admit()
        def try_admit(self,s):
            def let_in():return super(Protect,self).try_admit(s)
            if not self.active or len(self.live)<2:return let_in()
            if mode=='area'and self.now-s.t0<=self.W['slo']:return let_in()
            h=None
            for dest in self.live.values():
                if not dest.present or dest.leaving:continue
                k=self.free(dest,True)//SLOT
                if k>1 or (k and h is not None):return let_in()
                if k:h=dest
            if h is None:return let_in()
            if self.now<self.scheduled_until:return False
            self.clear_empty(h)
            self.use(h,'other',s)
            untouched=sum(a[1]for a in self.dsreuse_unused[h.id])
            claim=False
            for sid in h.sb:
                item=self.tagged_reuse.get(sid)
                if not item or item[0]!=h.id:continue
                a=self.S[sid]
                if a.rec is not None or a.ready is not None or a.host not in self.live or self.H[a.host].leaving:continue
                if a.sb_busy or self.current_cover(h,a):
                    claim=True;break
            args=[1,int(self.now-s.t0>self.W['slo']),1,int(any(k=='rec'for k,_ in self.admit_q)),untouched,int(claim),self.bank,self.W['tick']]
            flag=dispatch(mode,*args)
            if flag or (mode=='area' and args[1]) or claim or untouched:
                self.policy_trace.append([self.now,s.id,h.id,*args,flag])
            if not flag:return let_in()
            self.rv['holds']+=1
            self.origin.add(s.id)
            if mode=='area':
                charge=SLOT*self.W['tick']
                assert self.bank>=charge
                self.bank-=charge;self.billed+=charge
            self.scheduled_until=self.now+self.W['tick']
            self.push(self.scheduled_until,'reuse_end',self.scheduled_until,None)
            return False
        def summary(self,*argv):
            assert self.billed<=self.accumulated+1e-5 and self.bank>=0 and not self.admit_q
            self.rv.update(deferred=len(self.origin),earned_area=self.accumulated,spent_area=self.billed)
            return super().summary(*argv)
    return Protect
