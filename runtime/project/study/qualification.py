"""Fixed local qualification. Selection and interval family are fixed before evaluating new schedules."""
from renewal import *
from pathlib import Path
from collections import Counter
import json
ARMS_Q={'candidate':'safe|e/base.rolling:0','short':'safe|-/base.short:0','full':'safe|-/base.full:2',
        'early_full':'safe|e/base.full:0','same_greedy':'safe|e/base.rolling:0','no_reset':'off|e/base.rolling:0'}
PRIOR=['factor','compare','bridge','policy_test','retention_eval','urgent_eval','placement_control','field_screen']
def pool():
    prior=set()
    for tag in PRIOR:
        for j in json.loads((HERE/'runs'/tag/'plan.json').read_bytes())['jobs']:
            if isinstance(j,dict) and j.get('domain')=='trace':prior.add((j['site'],j['day']))
    out={}
    for site in ('jpl','caltech','palo'):
        rows=d.records(site)
        days={t for t,_,_,_ in rows}
        n=Counter(t for t,a,b,u in rows if a<=960<b)
        picks=[t for t,v in sorted(n.items())if (site,t) not in prior and t>='2019-07-01'and v>=8
               and datetime.date.fromisoformat(t).weekday()<5 and str(datetime.date.fromisoformat(t)+datetime.timedelta(days=1))in days]
        random.Random(473192+len(out)).shuffle(picks)
        out[site]=picks
    return out
def cases():
    tasks=[]
    for k,(site,days)in enumerate(pool().items()):
        assert len(days)>=18
        for i,dt in enumerate(days[:18]):
            tasks.append(dict(site=site,day=dt,seed=4600000+100*k+i,phase='validation',profile='8B',domain='trace',work_frac=.12))
    for shift in (False,True):
        for i in range(48):
            seed=4601000+100*int(shift)+i
            tasks.append(dict(phase='validation',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,
                     shift=shift,domain='shift'if shift else'regular',profile='8B',work_frac=.12))
    assert len(tasks)==150 and len(set(j['seed']for j in tasks))==150
    return tasks
class Checked(Renewal):
    greedy_test=False
    def attach_group(self):
        super().attach_group()
        if self.greedy_test:
            assert self.variant=='switch_cut_band'
            self.variant='greedy_switch_cut_band'
        self.due={}
        self.constraint_checks=0
    def on_stream_send(self,sid,log):
        super().on_stream_send(sid,log)
        if log.busy and self.valid(sid,log):
            assert self.tx[log.owner]>=self.now and self.rx[log.target]>=self.tx[log.owner]
            assert log.length+self.group<=512
            self.constraint_checks+=1
    def summary(self,*a):
        r=super().summary(*a)
        assert r['total_work_h']>=r['H']>=0 and self.constraint_checks>=self.c['stream_packets']
        assert self.c['stream_acks']<=self.c['stream_packets']+len(self.S)
        assert self.c['stream_used']>=0 and r['peak']<=26000
        r['network_checks']=self.constraint_checks
        return r
def method(j,pack,a,measured=True,truncate=None,perturb=False):
    class Model(Checked):
        greedy_test=a=='same_greedy'
    r=evaluate_renew(j,pack,ARMS_Q[a],measured,Model,truncate,perturb)
    if truncate is None:r['arm']=a
    return r
protect_run.simulate=method
NOTES="""Separate local qualification; common admission and intervention model, Qwen3-8B, one second. New scheduler inputs for this study, not new source tasks. 18 weekdays/site not present in archived study site/day panels and 48+48 synthetic four-host cuts with offsets and empirical independent process delays. Dynamic checkpoint pacing from synchronous ACK service, CPU and relay model only. One cold or warm replay position per scheduling quantum after the input. No future trace inspection. Candidate fixed to reset at retirement, early prompt and exposure-aware updates. Primary references short, full and early_full. Ablations same_greedy, no_reset. Endpoints D and A per 10,000 arrivals using ratios of totals; paired calendar-date clusters across sites and regime-stratified synthetic schedule bootstrap 30,000, max-studentized simultaneous 95% bands on the 12 primary contrasts (2 panels x 3 methods x 2 measures); separate ablation bands. Report resources, promotion and tail delay. Do not start cloud if reliability or all-cause advantage is unconfirmed versus a strong policy or adverse cost is unexplained. Do not retune on this panel or suppress unfavorable outcomes."""
if __name__=='__main__':
    study('qualification',cases(),list(ARMS_Q),NOTES,d4+['qualification.py']+['runs/'+n+'/plan.json'for n in PRIOR])

