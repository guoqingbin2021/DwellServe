"""Atomic warm role change only at an observed turn boundary. No bytes moved by the reassignment."""
from online import *
class Rotate(Online):
    swap=False
    hedge=False
    refresh_tail=False
    def on_gend(self,sid,ep):
        s=self.S[sid]
        normal=ep==s.epoch and s.state=='gen'
        super().on_gend(sid,ep)
        if not normal or s.state!='think' or not self.refresh_tail:return
        # Each exact sequential step is charged at the measured service rate. Restrict
        # this completion to a short suffix already covered by an idle copy.
        if not self.available(s)or s.sb is None or self.admit_q:return
        h=self.H[s.sb];n=s.ctx-s.sb_len
        if h.run or h.q or h.ngen or h.leaving or n>8 or n<=0:return
        mem,work,credit=self.inputs()
        if n>mem or self.free(h,False)<n:return
        fee=n*self.rate*(1+self.W['beta_pre'])
        if work<fee:return
        bucket=int((self.now-self.W['t_start'])//30)
        used=self.budget_use.get(bucket,0.)
        if self.price(s,s.ctx)>work:return
        self.unsynced[sid]=(s.sb,s.sb_len,s.ctx)
        if self.commit(s,h,s.ctx):
            self.budget_use[bucket]=used+max(fee,self.budget_use[bucket]-used)
            assert self.budget_use[bucket]<=30*self.W['work_frac']*len(self.live)+1e-7
            self.c['roundup']+=1
        else:self.unsynced.pop(sid,None)
    def kick(self,h):
        if h.gone or h.run or not h.q:return super().kick(h)
        j=min(h.q,key=lambda x:(x.kind=='sb',x.dl,x.seq))
        if j.kind=='sb' and self.unsynced.get(j.sid)==(h.id,j.p0,j.p0+j.n):
            self.unsynced.pop(j.sid)
            old=self.g.t_pre
            self.g.t_pre=lambda n,p:n*self.rate
            try:return super().kick(h)
            finally:self.g.t_pre=old
        if j.kind=='delta'and self.tickets.get(j.sid)==(h.id,j.p0,j.p0+j.n) and self.S[j.sid].state!='intr':
            self.tickets.pop(j.sid)
            old=self.g.t_pre
            self.g.t_pre=lambda n,p:n*self.rate
            try:return super().kick(h)
            finally:self.g.t_pre=old
        return super().kick(h)
    def switch(self,s):
        if (not self.swap or s.state!='think' or s.host is None or s.hit or s.pend or s.rec is not None
            or s.sb is None or s.sb_busy or s.kv!=s.ctx or s.ready or s.xfer or s.calls[s.k][3]):return False
        a,b=self.H[s.host],self.H[s.sb]
        if a.gone or a.leaving or b.gone or b.leaving:return False
        gap=s.ctx-s.sb_len
        if not 0<=gap<=8:return False
        need=a.prim[s.id];cap=b.sb[s.id]
        if self.free(b,False)+cap<need or cap>need:return False
        x=s.calls[s.k][0]
        def latency(h):
            return self.queue(h)+(mixed(x,s.ctx)if h.ngen else self.g.t_replay(x,s.ctx))
        own=latency(a)
        alt=latency(b)+gap*self.rate*(1+self.W['beta_pre']*bool(b.ngen))
        if alt>self.W['slo']:return False
        self.c['can_switch']+=1
        rescuing=own>self.W['slo']
        if not rescuing:
            if not self.hedge:return False
            # Predicted remaining time-at-risk plus occupied peer count, without peeking at the next delay.
            life=self.resid_life_samples(s)
            if len(b.prim)+1>len(a.prim) or self.match(b,life,0.)>=self.match(a,life,0.):return False
            if alt>own:return False
        assert a.prim[s.id]==12512 and cap==s.sb_len+512
        free0=self.mass;used0=self.primary_tokens
        a.prim.pop(s.id);b.sb.pop(s.id)
        a.sb[s.id]=cap;b.prim[s.id]=need
        s.host=b.id;s.kv=s.sb_len;s.sb=a.id;s.epoch+=1
        self.check(a);self.check(b)
        assert free0==self.mass and used0==self.primary_tokens
        self.c['role_switch']+=1
        self.c['rescuing']+=int(rescuing)
        if gap:
            self.tickets[s.id]=(b.id,s.kv,s.ctx)
            self.c['catch_up']+=gap
            s.rec=b.id
        return True
    def on_call(self,sid,ep):
        s=self.S[sid];book=self.switch(s)
        super().on_call(sid,ep)
        if book and s.kv<s.ctx:
            assert s.pend and s.rec==s.host
            self.after_state_ready(s)
def run_rotate(j,pack,arm,measured=True,cls=Rotate,truncate=None,perturb=False):
    flags=arm.split('/')[0]
    class Model(cls):
        swap='r'in flags
        hedge='h'in flags
        refresh_tail='t'in flags
    return simulate(j,pack,arm,measured,Model,truncate,perturb)
protect_run.simulate=run_rotate
d3=d2+['rotation.py']
if __name__=='__main__':
    study('rotation_dev',sample(),['r/base.rolling:0','rt/base.rolling:0','rht/base.rolling:0','er/base.rolling:0','ert/base.rolling:0','erht/base.rolling:0'],
     'Same input as online_check. r: rescue a predicted foreground miss at a warm destination. t: fill up to eight residual positions proactively. h: swap if no increase in queue, concurrency and lower estimated exit risk.',d3)
