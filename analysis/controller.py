"""Arithmetic and decision kernels. All lengths count KV positions. Times use seconds."""
from math import isfinite
from hashlib import sha256
STEP=0.07675515
BUDGET=1.0
SLOT=12512

def behind(prefix,end,outputs):
    """Disjoint half-open ranges contain completed generated positions only."""
    if not 0<=prefix<=end:raise ValueError('prefix outside committed history')
    last=n=0
    for left,right in outputs:
        if not last<=left<=right:raise ValueError('ill-formed history')
        n+=max(0,min(right,end)-max(left,prefix))
        last=right
    return n

def retire(n,step=STEP,budget=BUDGET,*,live=True,busy=False,repair=False):
    if n<0 or not 0<step or budget<0 or not all(map(isfinite,(step,budget))):
        raise ValueError('invalid history or time parameters')
    return bool(live and not busy and not repair and n*step>budget)

def reuse(free,reclaimed,delta):
    if not 0<=reclaimed<=free or not 0<=delta<=free:
        raise ValueError('local reservation cannot be committed')
    return max(0,delta-(free-reclaimed))

def primary_key(slack,latency,co_residents,probability,staying,worker):
    """Apply availability, capacity and failure-domain exclusions before ranking."""
    return (latency>slack,co_residents,probability,latency,not staying,worker)

def target_key(free,amount,standbys,from_source,slots,decoding,queue,risk,worker):
    if amount>free or slots<1:raise ValueError('receiver lacks room')
    return (from_source>=slots,-((free-amount)//(standbys+1)),decoding,queue,risk,worker)

def permitted(seed,session,pct):
    if not 0<=pct<=100:raise ValueError('eligibility outside [0,100]')
    x=sha256(f'budget27/{seed}/{session}'.encode()).digest()
    return int.from_bytes(x[:8],'big')*100<pct*2**64

def scan(copies,release):
    """The release callback must fence stale writes and return an ownership-checked extent."""
    reclaimed=[]
    for item in copies:
        gap=behind(item['confirmed'],item['end'],item['outputs'])
        if retire(gap,item.get('step',STEP),item.get('limit',BUDGET),live=item['active'],busy=item['busy'],repair=item.get('repair',False)):
            reclaimed.append(release(item['worker'],item['session'],item['version']))
    return reclaimed
