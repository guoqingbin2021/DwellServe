"""Development repair. Keep acknowledged tail until the exact matching prefix job
commits and decline live logging behind a permanent historical barrier. Both switches
tested separately. No movement of user state between different receivers."""
import joint_local as lab
import decision_fork as d
from handoff_local import Handoff
from collections import Counter
from commit_state import UNIT

class Frontier(Handoff):
    hold_ack=False
    barrier=False
    def attach_group(self):
        super().attach_group()
        self.held={};self.extra_counts=Counter()
    def discard(self,sid):
        if sid in self.held:
            h,j,p,k=self.held.pop(sid)
            self.extra_counts['discarded']+=k
    def drop_sb(self,s):
        self.discard(s.id)
        return super().drop_sb(s)
    def session_lost(self,s,h):
        self.discard(s.id)
        return super().session_lost(s,h)
    def begin_copy(self,s):
        if (self.barrier and s.state=='gen' and s.sb is not None and not s.sb_busy and
                s.id not in self.books and s.id in self.steps and self.segments.get(s.id) and s.sb_len<s.ctx):
            missing=sum(max(0,b-max(a,s.sb_len)) for a,b in self.spans.get(s.id,()))
            if missing*self.rate>self.W['slo'] and missing*self.rate>self.threshold:
                # This arm has no costly rebuild mechanism. Without a new context,
                # the serial gate prevents extending this prefix, even at zero queue.
                if self.scoring():self.extra_counts['silent']+=1
                return
        return super().begin_copy(s)
    def on_gend(self,sid,ep):
        s=self.S[sid];log=self.books.get(sid)
        if (self.hold_ack and s.epoch==ep and s.state=='gen' and s.sb_busy and log and self.valid(sid,log)
                and log.length>0 and sid not in self.held):
            job=self.op.get(sid)
            if job and job.p0+job.n==s.ctx:
                # The existing log already contains these exact positions. Reserve a
                # separate slot for future streaming; never take credit twice.
                k=log.length;h=self.H[s.sb]
                assert 0<k<s.gen_o and log.prompt==s.ctx and h.sb[sid]==s.ctx+512
                if self.free(h,False)>=k and self.mass+k<=self.P['limit']*len(self.live)*self.g.cap:
                    h.sb[sid]+=k;self.mass+=k
                    self.held[sid]=(h.id,job,s.ctx,k)
                    self.extra_counts['held']+=k;self.check(h)
        return super().on_gend(sid,ep)
    def on_chunk(self,hid,arg):
        job,k=arg
        ans=super().on_chunk(hid,arg)
        if job.kind!='sb' or job.sid not in self.held:return ans
        sid=job.sid;dest,tag,p,n=self.held[sid]
        if job is tag and job.done==job.n:
            s=self.S[sid]
            if s.sb!=dest or self.op.get(sid) is not tag:
                self.discard(sid);return ans
            assert s.sb_len==p and hid==dest and not s.sb_busy and s.ctx>=p+n
            assert self.H[hid].sb[sid]==p+n+512 and any(a==p and b>p+n for a,b in self.spans[sid])
            s.sb_len+=n;self.held.pop(sid)
            self.extra_counts['linked']+=n
            self.check(self.H[hid])
        return ans
    def summary(self,*a):
        z=super().summary(*a)
        assert not self.held
        for key in ('held','discarded','linked','silent'):z[key]=self.extra_counts[key]
        assert z['held']==z['discarded']+z['linked']
        return z
def select(phase,arm,j):
    if phase!='stream-frontier':
        from live_check import choose
        return choose(phase,arm,j)
    policy,op=arm.split('_')
    class Model(Frontier):
        hold_ack=op in ('defer','both')
        barrier=op in ('stop','both')
        placement_policy='original'
        reset_mode=policy if policy!='off' else 'off'
        append_fee=d.append_cost()
    return Model
if __name__=='__main__':
    arms=[p+'_'+s for p in ('off','risk','guarded')for s in ('base','stop','defer','both')]
    lab.study('stream-frontier',arms,"""17 fit schedules only. Equal budgets. Stage-specific comparison of pausing a live log if it cannot bridge a serial history gap under the unchanged no-expensive-repair controller. A separate ablation retains delayed ACKs already paid for on the correct destination while a matching input job is still active. All extra storage is charged. Promotion can occur only after the input is committed. Tests include full system impacts and optional timing branches. No policy selection on the 24-schedule extension.""",['stream_frontier.py','handoff_local.py','continuity_menu.py','repair_admission.py','local_menu.py'],20)

