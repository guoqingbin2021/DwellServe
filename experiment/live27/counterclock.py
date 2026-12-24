"""Conditional timing checks against the unmodified replay tables and same tick protocol.
These are reduced timing models, not calls to a policy with access to observed outcomes.
"""
from pathlib import Path
import math,statistics,sys
from plan import R
ARCH=R.parent/'freeze27/github'
sys.path.insert(0,str(ARCH/'runtime/project/final_study/submission27/freeze27'))
import replay_day as baseline
baseline.swap_table()
import fclock
def billed(n,p):return baseline.billed(int(n),int(p))
def concurrent(n,p):return baseline.concurrent(int(n),int(p))
def primary_clock(j):
    return billed(j['x'],j['ctx']-j['x']),baseline.batched(1,j['ctx']+3000)
def front_clock(j):
    b=j['b']
    start=sum(billed(128,p-128) for p in j['fg'])
    return start,baseline.batched(b,math.ceil(sum(p+3000 for p in j['fg'])/b))
def replay_quote(j,ack):
    left=ack//128*128
    n=j['ctx']+j['n']-left
    return concurrent(n,left),billed(n,left),math.ceil(n/1024)
def fragment_cost(target):
    return fclock.fee(0,target,124) if target else 0.
def estimate(j,warm,scale=None):
    """Predict event time without using the current pair's acknowledgments or timing."""
    scale=scale or {}
    def coefficient(key):return scale.get(key,1.)
    t0,dt=primary_clock(j)
    t0*=coefficient('first');dt*=coefficient('decode')
    stop=t0+dt*(j['n']-1)
    tick=t0+j['tick']
    onset,fg=front_clock(j)
    now=onset*coefficient('front_first'+str(j['b']))
    frame=fg*coefficient('front'+str(j['b']))
    prefix=goal=0;count=0;over=0
    while now<stop:
        if warm:
            while tick<=now+1e-10:
                generated=min(j['n'],max(0,int((tick-t0)/dt)))
                goal=max(goal,j['ctx'],(j['ctx']+generated)//128*128)
                tick+=1.
        m=prefix<goal
        if m:
            extra=fclock.increment(prefix,124)
            cost=(fg+extra)*coefficient('mixed'+str(j['b']))
        else:cost=frame
        now+=cost
        if now<=stop:
            count+=1
            if m:
                prefix=min(goal,prefix+124)
                over+=extra
        assert count<3000
    nominal,plain,segments=replay_quote(j,prefix)
    report=scale.get('notice',.295)
    # The frozen rate already embeds concurrent slowdown, so do not add
    # a second interleaving charge to this estimate.
    recovery=nominal*coefficient('service')
    cut=report+recovery
    return dict(first=t0,decode=dt,ack=prefix,issued=goal,ready=t0+cut,cut=cut,service=recovery,notice=report,
                steps=count,add=over,decision=int(t0+cut<=1))
def fit(frame):
    assert set(frame.phase)=={'cal'} and len(frame)==36
    rows=frame[frame.kind=='warm']
    med=statistics.median
    ratio=lambda v:float(med(z for z in v if z>0 and math.isfinite(z)))
    scale=dict(first=ratio(rows.ttft/rows.raw_first),decode=ratio(rows.decode/rows.raw_decode),
               notice=float(med(rows.detect)),service=ratio(frame.dispatch_to_token/frame.fixed_cost))
    for b in ('1','2'):
        u=frame[frame.b==int(b)]
        cold=u[u.kind=='cold']
        scale['front_first'+b]=ratio(cold.fg_first_max/cold.model_fg_first)
        scale['front'+b]=ratio(cold.fg_solo/cold.model_fg_step)
        # Median of per-episode ratios. Empty mixed episodes have no step time.
        scale['mixed'+b]=ratio(u.mix_ratio)
    return scale
