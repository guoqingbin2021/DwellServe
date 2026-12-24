"""Charge delayed attachment time using local A40 measurements in a paired replay.
Job scheduling and bill are both affected; pending tokens never become visible early."""
import decision_fork as d
import joint_local as lab
from stream_frontier import Frontier
import numpy as np,pandas as pd,math,json
from functools import lru_cache
P=d.DIR/'local'/'pending-device'
PHASE='live-check'
CHOICE='risk_both'
ARMS=[p+'_'+k for p in ['off','risk','guarded']for k in ['base','stop','defer','both']]
def inputs():
    return [P/f"{i:03}.json"for i in range(24)]
@lru_cache(1)
def measured():
    rows=[]
    for i,p in enumerate(inputs()):
        z=json.loads(p.read_bytes())
        assert z['job']['i']==i and z['live_bytes']==4*147456
        rows.append(dict(id=i,card=z['job']['card'],dest=z['job']['dest'],q=z['job']['q'],m=z['job']['m'],
            order=z['job']['order'][0],sender=z['source_ms'],receiver=z['receiver_ms'],late=z['late_input_ms'],
            **{a+'_'+k:v for a,r in z['results'].items()for k,v in r.items()}))
    rows=pd.DataFrame(rows)
    assert len(rows)==24 and rows.groupby('card').size().eq(8).all()
    assert rows.retain_exact.all()and rows.discard_exact.all()and rows.retain_layers.eq(36).all()and rows.discard_layers.eq(36).all()
    return rows
class Charged(Frontier):
    def attach_group(self):
        super().attach_group()
        self.paid_links={}
        self.stopped=set()
        self.silent_history={}
    def issue_call(self,s):
        if s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None:
            self.silent_history.pop(s.id,None)
        return super().issue_call(s)
    def drop_sb(self,s):
        if s.sb is not None:self.silent_history.pop(s.id,None)
        return super().drop_sb(s)
    def session_lost(self,s,h):
        self.silent_history.pop(s.id,None)
        return super().session_lost(s,h)
    def commit(self,s,h,p):
        if s.id in self.silent_history:
            # If a blocked prefix could be extended in this epoch the certificate would be unsound.
            assert self.silent_history[s.id][0]!=s.sb or s.sb is None,('blocked prefix extended',s.id,s.sb_len)
        return super().commit(s,h,p)
    def begin_copy(self,s):
        old=self.extra_counts['silent']
        ans=super().begin_copy(s)
        if self.extra_counts['silent']>old:
            assert s.sb is not None and s.id not in self.books and not s.sb_busy
            self.silent_history[s.id]=(s.sb,s.sb_len)
            self.stopped.add((s.id,s.k))
        return ans
    def on_chunk(self,hid,arg):
        j,k=arg;h=self.H[hid]
        if id(j) in self.paid_links:
            assert self.paid_links.pop(id(j)) is j
            return super().on_chunk(hid,arg)
        if (j.kind=='sb'and self.hold_ack and h.run is j and not h.gone and j.done+k==j.n and j.sid in self.held):
            dest,tag,p,n=self.held[j.sid];s=self.S[j.sid]
            if tag is j and dest==hid and s.sb==hid and self.op.get(j.sid) is j:
                # Sensitivity charge. Sequential groups of <=4, slowest matched
                # attach for every group, plus calibrated co-residency surcharge.
                duration=math.ceil(n/4)*self.bill*(1+self.W['beta_pre']*int(h.ngen>0))
                b=int((self.now-self.W['t_start'])//30)
                old=self.budget_use.get(b,0.)
                if old+duration>30*self.W['work_frac']*len(self.live):
                    assert h.sb[s.id]==p+n+512
                    h.sb[s.id]-=n;self.mass-=n;self.discard(s.id)
                    self.c['declined_attach']+=1;self.check(h)
                else:
                    self.budget_use[b]=old+duration
                    h.run=None
                    self.block(h,j,duration)
                    self.paid_links[id(j)]=j
                    self.push(self.now+duration,'chunk',hid,arg)
                    if self.scoring():
                        self.c['paid_attach']+=1;self.c['billed_attach_us']+=round(1.e6*duration)
                    return
        return super().on_chunk(hid,arg)
    def summary(self,*a):
        z=super().summary(*a)
        assert not self.paid_links
        for k in ('paid_attach','billed_attach_us','declined_attach'):z[k]=self.c[k]
        z['silent_turns']=len(self.stopped)
        return z
def choose(phase,arm,j):
    assert phase==PHASE
    role,scheme=arm.split('_')
    class Model(Charged):
        hold_ack=scheme in ('defer','both')
        barrier=scheme in ('stop','both')
        reset_mode=role
        placement_policy='original'
        append_fee=d.append_cost()
        bill=float(measured().retain_append_ms.max())*.001
    return Model
def main():
    df=measured()
    df.to_csv(d.OUT/'pending-hardware.csv',index=False)
    print(df[['retain_restore_ms','discard_restore_ms','retain_append_ms','sender','receiver']].describe().round(4).to_string(),flush=True)
    files=['pending_device.py','live_check.py','stream_frontier.py','handoff_local.py','continuity_menu.py','repair_admission.py','local_menu.py']+[p.relative_to(d.HERE).as_posix()for p in [P/'plan.json']+inputs()]
    note="""Preselected risk_both for an accounting stress, not independent evaluation. Use original 17 fit schedules and original full 3 x 4 streaming factorial. Every late attachment occupying n positions is conservatively charged ceil(n/4) times the maximum of all 24 local four-position attach measurements. Apply interference multiplier when co-resident. Occupy actual destination until complete and charge 30s bucket before dispatch, skip on exhaustion. Keep CPU overhead separate. No stream rescue after permanently blocked history. Compare against off_base and risk_base, report all original ablations. No endpoint or test tuning and no independent or cloud runs."""
    lab.study(PHASE,ARMS,note,files,20)
    for j in lab.tasks():
        for arm in ARMS:
            if arm.split('_')[1] not in ('base','stop'):continue
            fn=f"{j['seed']}-{arm}.json.gz"
            x,y=(d.readz(lab.HOME/k/fn)for k in ['stream-frontier',PHASE])
            assert all(x[k]==y[k] for k in d.KEYS) and x['exits_detail']==y['exits_detail']
    print('102 no-attachment controls matched.')
if __name__=='__main__':main()

