"""Strict replay. Choose KV packet size from current receiver service and ACK phase."""
from paused import *
from service import profile,UNIT
from functools import lru_cache
@lru_cache(150000)
def envelope(available,rate,step,latency,busy,profile_items,hop_seconds):
    # Quantized to integer microseconds by caller. One completed decode reveals the previous KV.
    # Steady-state uniform phase, no other traffic. Maximal time coverage before packet arrival.
    choices=[]
    for k,cost in profile_items:
        length=step+cost/k
        wait=cost+k*hop_seconds
        if wait>=k*length:continue
        # n positions arrive every period k*length. Age is in [1+w/L, k+1+w/L).
        # Timely iff floor(age) <= floor((available-delay)/rate).
        share=sum(max(0.,min(1.,(((available-delay)//rate)-wait/length)/k))for delay in latency)/len(latency)
        choices.append((-share,cost/k,k))
    return min(choices)[2] if choices else 0

class Cadence:
    packets='prior'
    def select_size(self,s):
        if self.packets=='prior':return super().select_size(s)
        if self.packets in ('one','two','four'):return {'one':1,'two':2,'four':4}[self.packets]
        assert self.packets=='receiver'
        host=self.H[s.host]
        # If no receiver yet, keep the reference interval until the next committed turn.
        if s.sb is None:return super().select_size(s)
        target=self.H[s.sb]
        busy=int(target.ngen>0)
        cost=self.rate*(factor(1,s.ctx) if busy else 1.)
        step=self.g.t_dec(host.ngen+1,s.ctx)
        cast=lambda x:round(x*1e6)
        v=envelope(cast(self.admission_slack(s)),cast(cost),cast(step),self.cad_delays,busy,
                   self.cad_profile,cast(self.hops*8*UNIT/(1.e6*self.speed)))
        return v or super().select_size(s)
    def attach_group(self):
        super().attach_group()
        self.cad_profile=tuple((k,round(x*1e6))for k,x in profile().items())
        self.cad_delays=tuple(round(x*1e6)for x in self.delays)
        self.cad_records={}
    def session_lost(self,s,h):
        # Read-only observables before the engine freezes this call.
        rec=None
        if s.state=='gen':
            log=self.books.get(s.id)
            rec=dict(phase=self.segments.get(s.id,0),acked=log.length if log else 0,
                     slack=self.admission_slack(s),p=s.ctx,committed=s.sb_len,
                     had=s.sb is not None,active=bool(self.H[s.sb].ngen)if s.sb is not None else False)
        out=super().session_lost(s,h)
        if rec is not None and self.scoring():
            rec.update(n=s.ctx-rec['p'])
            self.cad_records[h.id,s.id]=rec
        return out
    def summary(self,*args):
        z=super().summary(*args)
        records=[]
        for event in z['exits_detail']:
            for y in event['loss']:
                if y['at_loss']!='gen':continue
                v=self.cad_records[event['host'],y['sid']]
                assert v['n']>=v['acked']
                records.append(dict(**v,host=event['host'],sid=y['sid'],promoted=y['promoted'],hold=y['hold'],
                    ready=y['ready'],within=y['within'],usable=y['usable']))
        z['interruptions']=records
        return z
def policy(arm):
    which,stop=arm.split('_')
    class Candidate(Cadence,Pause,panel.algo.controller('risk_both')):
        packets=which
        policy=stop
    return Candidate

