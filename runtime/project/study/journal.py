"""Causal transfer of contiguous output segments to an existing standby. Uses the 512-position reservation."""
from field_screen import *
from commit_state import UNIT
import math
from collections import Counter
from dataclasses import dataclass
@dataclass
class Log:
    owner:int
    target:int
    prompt:int
    stamp:tuple
    step:float
    length:int=0
    busy:bool=False
    def count(self,t):return max(0,int((t-self.stamp[-1]+1.e-9)/self.step))
class Journal(Placement):
    enabled=True
    group=4
    hops=2
    speed=100.
    packing=.00624085
    extra_lag=0.
    strict=False
    def attach_group(self):
        self.books={};self.frozen={};self.tx={};self.rx={};self.steps={}
        self.duration=self.group*UNIT*8/(1.e6*self.speed)
        self.stream_start={}
        super().attach_group()
    def drop_sb(self,s):
        self.books.pop(s.id,None)
        return super().drop_sb(s)
    def start_gen(self,s):
        h=self.H[s.host]
        # The simulator forecasts constant-rate decode at start. No future token count is used.
        self.steps[s.id]=self.g.t_dec(h.ngen+1,s.ctx)*(1+self.W['beta_dec']*(h.run is not None))
        super().start_gen(s)
        self.begin_copy(s)
    def on_gend(self,sid,ep):
        s=self.S[sid]
        if ep==s.epoch and s.state=='gen':
            self.books.pop(sid,None);self.steps.pop(sid,None)
        return super().on_gend(sid,ep)
    def enqueue(self,h,j):
        super().enqueue(h,j)
        if j.kind=='sb':self.begin_copy(self.S[j.sid])
    def begin_copy(self,s):
        if not self.enabled or s.sb is None or s.id in self.books or s.id not in self.steps:return
        if s.state!='gen' or s.host is None or s.host not in self.live or self.H[s.host].leaving:return
        if s.sb not in self.live or self.H[s.sb].leaving:return
        r=self.calls[self.index[s.id,s.k]]
        if r[2]+r[4]>=self.W['slo']:return
        log=Log(s.host,s.sb,s.ctx,(s.epoch,s.k,s.gen_start),self.steps[s.id])
        self.books[s.id]=log
        self.schedule(s.id,log)
    def schedule(self,sid,log):
        end=log.length+self.group
        if end>512:return
        t=max(self.now,log.stamp[-1]+(end+1)*log.step+1.e-8)
        self.push(t,'stream_send',sid,log)
    def valid(self,sid,log):
        if self.books.get(sid)is not log:return False
        s=self.S[sid]
        assert (s.epoch,s.k,s.gen_start)==log.stamp and s.state=='gen'
        assert s.host==log.owner and s.sb==log.target and s.ctx==log.prompt
        return all(h in self.live and not self.H[h].leaving for h in (log.owner,log.target))
    def on_stream_send(self,sid,log):
        if not self.valid(sid,log):return
        assert not log.busy and log.count(self.now)>log.length+self.group
        dest=self.H[log.target]
        assert dest.sb[sid]>=512 and log.length+self.group<=512
        b=int((self.now-self.W['t_start'])//30)
        used=self.budget_use.get(b,0.)
        if used+self.packing>30*self.W['work_frac']*len(self.live):
            if self.scoring():self.c['stream_cap_drop']+=1
            return
        self.budget_use[b]=used+self.packing
        # One full duplex interface per worker. Relay aggregate bandwidth is assumed nonblocking.
        start=max(self.now+self.packing,self.tx.get(log.owner,0.))
        if self.hops==2:
            self.tx[log.owner]=start+self.duration
            finish=max(self.tx[log.owner],self.rx.get(log.target,0.))+self.duration
        else:
            finish=max(start,self.rx.get(log.target,0.))+self.duration
            self.tx[log.owner]=finish
        self.rx[log.target]=finish
        log.busy=True
        if self.scoring():
            self.c['stream_packets']+=1
            self.c['stream_bytes']+=self.hops*self.group*UNIT
        self.push(finish+self.extra_lag,'stream_done',sid,log)
    def on_stream_done(self,sid,log):
        if not self.valid(sid,log):return
        assert log.busy
        log.length+=self.group;log.busy=False
        assert log.length<log.count(self.now)and log.length<=512
        if self.scoring():self.c['stream_acks']+=1
        self.schedule(sid,log)
    def session_lost(self,s,h):
        c=s.ctx;live=s.state=='gen'
        log=self.books.pop(s.id,None)
        self.steps.pop(s.id,None)
        super().session_lost(s,h)
        if live:
            n=s.ctx-c
            if self.scoring():self.c['interrupted']+=1
            if log is not None:
                assert log.target==s.sb and log.owner==h.id and c==log.prompt
                assert not log.length or log.length<n
            k=log.length if log else 0
            self.frozen[s.id]=(c,n,k,log.target if log else -1)
            if self.scoring():
                self.c['frozen']+=int(k>0)
                self.c['generated']+=n
                self.c['frozen_kv']+=k
        elif s.state!='intr':self.frozen.pop(s.id,None)
        else:self.frozen.pop(s.id,None)
    def ready_log(self,s):
        pending=self.frozen.get(s.id)
        if not pending:return None
        p,n,k,dest=pending
        if s.host!=dest or s.kv>p or self.H[dest].gone:k=0
        return p,n,k
    def snapshot(self,s):
        ctx,left,extra=super().snapshot(s)
        if s.state=='intr' and s.id in self.frozen and self.strict:
            p,n,k,h=self.frozen[s.id]
            left-=max(0,n-8)*self.rate
        return ctx,left,extra
    def kick(self,h):
        if h.run is not None or h.gone or not h.q:return super().kick(h)
        j=min(h.q,key=lambda q:(q.kind=='sb',q.dl,q.seq))
        if j.kind not in ('rec','delta'):return super().kick(h)
        s=self.S[j.sid]
        if s.state!='intr' or h.id!=s.host:return super().kick(h)
        entry=self.ready_log(s)
        if not entry:return super().kick(h)
        p,n,k=entry
        if not k and not self.strict:return super().kick(h)
        if not n:return super().kick(h)
        assert s.ctx==p+n==j.p0+j.n and j.p0<=p and n>k
        offset=j.p0+j.done
        count=min(self.g.chunk,j.n-j.done)
        end=offset+count
        if end<=p:return super().kick(h)
        old=self.g.t_pre
        # Preserve original cost model for the missing prompt. Confirmed output KV can only
        # be appended after this point. Charge one paid replay step per unprotected trailing position.
        remain=n-k
        serial=remain if self.strict else min(8,remain)
        first_serial=p+n-serial
        tail=max(0,end-max(offset,first_serial))
        prior=max(0,min(end,p)-offset)
        bulk=max(0,min(end,first_serial)-max(offset,p+k))
        def adjusted(size,at):
            assert size==count and at==offset
            return (old(prior,offset)if prior else 0.)+(old(bulk,max(offset,p+k))if bulk else 0.)+tail*self.rate
        self.g.t_pre=adjusted
        try:ans=super(Timed,self).kick(h)
        finally:self.g.t_pre=old
        assert h.run is j
        if tail:self.touched.add(s.id)
        if self.scoring():
            self.c['stream_promoted']+=int(k>0 and offset<=p)
            self.c['stream_used']+=max(0,min(end,p+k)-max(offset,p))
        return ans
    def resume_gen(self,s):
        self.frozen.pop(s.id,None)
        return super().resume_gen(s)
    def summary(self,*args):
        assert not self.books and not self.frozen
        r=super().summary(*args)
        r['network_gb']=self.c['stream_bytes']/1.e9
        r['stream_work_h']=self.c['stream_packets']*self.packing/3600.
        r['total_work_h']=r['H']+r['stream_work_h']
        return r
def invoke(j,pack,a,measured=True):
    class Device(Journal):
        enabled=not a.startswith('off-')
        strict=j.get('strict',False)
        speed=j.get('speed',100.)
    return runone(j,pack,a.removeprefix('off-'),Device)
protect_run.simulate=invoke
def study(tag,jobs,arms,note,files=()):
    protect_run.run(tag,jobs,arms,'calibrated',note,FILES2+['field_screen.py','journal.py','commit_state.py']+list(files))
if __name__=='__main__':
    study('journal_dev',dev(),['base.bound','base.short','base.density','base.full','bayes.bound'],
        'Development. Same 12% charged work cap incl 6.24ms loopback per 4 output KV. Simulated 100Mbps full duplex workers and two hops. Unfinished transfers discarded at fault. Sequential replay last eight uncovered outputs and bulk earlier output. No direct foreground slowdown from host transfer. Timing study, not a correctness proof.')

