"""One original scan period to start a missing standby. Then require evidence; no extra budget.
Use the unchanged 1% ledger, early return does not refund the charge.
"""
from collections import Counter
from lease import wrap
from takeover import credible
def one_scan(parent):
    Ledger=wrap(parent,'bounded')
    existing=credible(parent).evidence
    class Guard(Ledger):
        def attach_group(self):
            super().attach_group()
            self.dsg_rows=[]
            self.dsg_c=Counter()
        def status(self):
            receiver=None
            for h in self.live.values():
                if h.present and not h.leaving:
                    k=self.free(h,True)//12512
                    if k>1 or (k and receiver is not None):return 'several'
                    if k:receiver=h
            if receiver is None:return 'none'
            if not receiver.sb:return 'empty'
            if existing(self):return 'confirmed'
            for sid in receiver.sb:
                s=self.S[sid]
                if s.sb!=receiver.id or s.host not in self.live or self.H[s.host].leaving:continue
                if s.ready is not None or s.rec is not None or s.host==receiver.id:continue
                op=self.op.get(s.id)
                if s.sb_busy and op is not None and op.kind=='sb' and op.p0+op.n>s.sb_len and op.p0+op.n<=12000:
                    return 'building'
            return 'unusable'
        def try_admit(self,s):
            n=self.dslease_serialno
            result=super().try_admit(s)
            if self.dslease_serialno!=n:
                assert not result and self.dslease_owner==s.id
                d=self.dslease_ledger[-1]
                assert d[3]>=1 and self.W['tick']==1
                self.dsg_rows.append([self.now,s.id,self.now-s.t0,self.status(),[],None])
                self.dsg_c['opened_'+self.dsg_rows[-1][3]]+=1
                if d[3]>self.W['tick']:
                    self.push(self.now+self.W['tick'],'check_standby_progress',s.id,self.dslease_serialno)
            return result
        def cancel_wait(self):
            if self.dslease_owner is not None:
                assert self.dsg_rows[-1][1]==self.dslease_owner and self.dsg_rows[-1][-1] is None
                self.dsg_rows[-1][-1]=self.now
            return super().cancel_wait()
        def on_check_standby_progress(self,sid,epoch):
            if (self.dslease_owner,self.dslease_serialno)!=(sid,epoch):return
            status=self.status()
            self.dsg_rows[-1][4].append(status)
            self.dsg_c['observed_'+status]+=1
            if status not in ('confirmed','building'):
                self.dsg_c['early_returns']+=1
                self.cancel_wait()
                if self.admit_q:self.drain_admit()
            elif self.now+self.W['tick']<self.dslease_armed+self.dslease_ledger[-1][3]:
                self.push(self.now+self.W['tick'],'check_standby_progress',sid,epoch)
        def summary(self,*args):
            z=super().summary(*args)
            assert len(self.dsg_rows)==len(self.dslease_ledger)
            for (at,owner,age,initial,steps,end),d in zip(self.dsg_rows,self.dslease_ledger):
                assert at==d[0] and age>1 and 0<=end-at<=d[3]+1e-6
                assert initial in ('empty','confirmed','building','unusable')
                assert all(s in ('confirmed','building')for s in steps[:-1])
                assert end-at<=1+len(steps)+1e-6
                if steps and steps[-1] not in ('confirmed','building'):assert abs(end-at-len(steps))<1e-6
            z['policy'].update(self.dsg_c)
            z['policy']['observations']=self.dsg_rows
            return z
    return Guard

