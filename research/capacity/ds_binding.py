"""Existing opened days only. Is the fixed per-position pacing charge material when no receiver exists?"""
from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from locked import *
import pandas as pd,numpy as np
from summarize import flatten,old
from service import profile
def channels(parent,mode):
    class Meter(parent):
        def attach_group(self):
            super().attach_group()
            self.meter_stats=Counter()
            self.noreceiver=set()
        def select_size(self,s):
            k=super().select_size(s)
            if s.sb is None and mode=='bound':return 0
            return k
        def start_gen(self,s):
            vacant=s.sb is None
            if vacant:self.noreceiver.add(s.id)
            else:self.noreceiver.discard(s.id)
            super().start_gen(s)
            k=self.segments.get(s.id,0)
            if self.scoring():
                self.meter_stats['turns']+=1
                self.meter_stats['vacant']+=int(vacant)
                if vacant and k:self.meter_stats['unbound_paced']+=1
                if k:self.meter_stats['paced']+=1
        def on_stream_send(self,sid,log):
            if mode=='bound' and self.valid(sid,log):assert sid not in self.noreceiver
            return super().on_stream_send(sid,log)
        def summary(self,*args):
            z=super().summary(*args);z['meter_stats']=dict(self.meter_stats)
            return z
    return Meter
def previous(j,arm):
    return read(CONF/f"{j['seed']}-{arm}.json.gz")if j['phase']=='smith_test'else result(j,old[arm])
def get(j):
    if j['phase']=='smith_test':return pack(json.dumps(j,sort_keys=True))[:2]
    return m.cache_job(json.dumps(j,sort_keys=True))[1],m.scores(j['seed'])
def tidy(j,z,k,g,p):
    t=flatten(j,'obs.'+k,g,z,p)
    t.update(method=k,**z.get('meter_stats',{}))
    for field in ['first_wait','first_solo','first_compute','first_exposed','first_drain','first_already','wait_p99','admitted','calls','wall','decision_p99','tick_time_ms','ready1','ready_p95','promoted','stream_work_h','evict','G','A_all_turns']:
        t[field]=z.get(field,0)
    t['gen']=len(z['interruptions'])
    t['full']=sum(l['p']==l['committed']for l in z['interruptions'])
    for n in (1,2):
        ev=[a['loss']for a in z['exits_detail'] if len(a['loss'])==n]
        t[f'events{n}']=len(ev)
        t[f'timely{n}']=sum(int(r['within'])for e in ev for r in e)
    assert t['events1']+2*t['events2']==t['loss']
    assert t['timely1']+t['timely2']==t['within']
    assert all(len(z['sets'][field])==t[field] for field in ('E','D','A')) and t['A']==sum(t[x]for x in t if x.startswith('first_'))
    return t
def probe(j):
    q=P/'probe'/str(j['seed'])
    if q.exists():return
    b,score=get(j);rows=[]
    for arm in (CAND,'spread.release'):
        ctl=previous(j,arm)
        for mode in ('legacy','bound'):
            with patch.object(decision,'scores',lambda seed:score):z=d.runone(j,b,'base.full',channels(model(j,arm,'m20'),mode))
            check(z,ctl,'m20')
            if mode=='legacy':
                for name in ['D','A','onsite','loss','within','place_hash','dispatch_hash','plan_hash']:assert z[name]==ctl[name],name
            rows.append(tidy(j,z,arm+'-'+mode,'m20',j['phase']))
    stable(q,rows)
def select(jobs,n):
    return [j for site in ['jpl','caltech','palo']for j in sorted((j for j in jobs if j['site']==site),key=lambda j:hashlib.sha256(('ds-cap-v1/'+str(j['seed'])).encode()).digest())[:n]]
if __name__=='__main__':
    js=select(sweep(),6)+select(proof()['jobs'],6)
    (P/'probe').mkdir(exist_ok=True)
    print('cases',len(js),profile(),flush=True)
    stable(P/'probe/plan2.json',dict(jobs=js,code=sha(Path(__file__)),goal='matched legacy vs withholding new streaming when no receiver at generation start. Opened calendars, diagnostic only.'))
    m.launch(probe,js,16)
    f=pd.DataFrame([x for j in js for x in json.loads((P/'probe'/str(j['seed'])).read_bytes())])
    f.to_csv(P/'probe.csv',index=False)
    print(f.groupby(['panel','method'])[['N','D','A','onsite','exposed_exits','gpu','charged_network_gb','turns','unbound_paced','vacant','paced']].sum().round(2).to_string())
    print(f.groupby(['panel','method']).ttft_p99.median())


