"""Fixed-endpoint analysis. A scheduling draw includes all arrivals; paired cluster resampling."""
from qualification import *
import pandas as pd,numpy as np
def collect(name,arms,joblist):
    folder=HERE/'runs'/name
    spec=json.loads((folder/'plan.json').read_bytes())
    assert spec['jobs']==joblist and spec['arms']==list(arms)
    assert all(digest(ROOT/k)==v for k,v in spec['sources'].items())
    records=[]
    for j in spec['jobs']:
        with gzip.open(folder/f"{j['seed']}.json.gz",'rb')as f:data=json.load(f)
        assert [v['arm']for v in data]==list(arms)
        assert len({(v['N'],v['digest'],v['timing_digest'],v['exits'])for v in data})==1
        for v in data:
            assert all(v[k]==x for k,x in j.items())
            assert v['D']<=v['A']<=v['N']and v['peak']<=26000 and v['mean_mem']<=20.00001
            events=v.pop('exits_detail')
            assert sum(len(e['loss'])for e in events)==v['loss'] and len(events)==v['exits']
            bad=set()
            for e in events:
                for y in e['loss']:
                    if y['scored']and not y['within']:bad.add(y['sid'])
            assert len(bad)<=v['D']
            v.pop('recovery_plans',None)
            c=v.pop('counts')
            assert c.get('stream_packets',0)>0 and c['stream_bytes']==v['network_gb']*1e9 or abs(c['stream_bytes']-v['network_gb']*1e9)<1e-3
            assert abs(v['stream_work_h']*3600-sum(c.get('paid_'+str(k),0)*profile()[k]for k in (1,2,4)))<1e-4
            assert c['stream_bytes']==sum(c.get('paid_'+str(k),0)*k*UNIT*2 for k in (1,2,4))
            v['panel']='trace'if j['domain']=='trace'else'synthetic'
            for k in ['early_issued','discard_speculative','reset_decisions','reset_moved','reset_avoidable','stream_used','stream_packets','stream_acks','stream_cap_drop','paid_1','paid_2','paid_4','interrupted','frozen','frozen_kv','reuse_output','gap','strict_active','menu_active']:v[k]=c.get(k,0)
            records.append(v)
    t=pd.DataFrame(records)
    assert len(t)==len(joblist)*len(arms) and not t.duplicated(['arm','seed']).any()
    return t
def totals(df,group):
    sums=['N','D','A','loss','exposed_exits','onsite','within','H','R','network_gb','stream_work_h','total_work_h','calls','first_compute','first_wait','first_solo','reset_decisions','reset_moved','reset_avoidable','early_issued','discard_speculative','stream_packets','stream_cap_drop','paid_1','paid_2','paid_4','stream_used','frozen_kv','interrupted','frozen','gap','strict_active','menu_active']
    other=['mean_mem','delay_p99','ttft_p99','early_p99','reset_p99','tick_time_ms']
    t=df.groupby([group,'arm'],as_index=False).agg({**dict.fromkeys(sums,'sum'),**dict.fromkeys(other,'mean')})
    for k in ['D','A','loss']:t[k+'10']=t[k]*10000/t.N
    t['per_exit']=t.onsite/t.exposed_exits
    t['gb_per_session']=t.network_gb/t.N
    t['work_per_session']=3600*t.total_work_h/t.N
    return t
def contrast(df,arms,reference,panels=('trace','synthetic'),reps=30000,seed=390170):
    rng=np.random.default_rng(seed)
    draws=[];rows=[]
    for group in panels:
        g=df[df.panel==group]
        if g.empty:continue
        g=g.copy()
        g['unit']=g.day.astype(str)if group=='trace'else g.seed.astype(str)
        q=g.groupby(['domain','unit','arm'])[['D','A','N']].sum().unstack()
        strata=q.index.get_level_values(0)
        blocks=[np.flatnonzero(strata==k) for k in strata.unique()]
        w=np.zeros((reps,len(q)),dtype=float)
        for b in blocks:w[:,b]=rng.multinomial(len(b),np.full(len(b),1./len(b)),size=reps)
        denom=q['N',reference].to_numpy()
        boot_n=w@denom
        for arm in arms:
            assert np.array_equal(q['N',arm],denom)
            for k in ['D','A']:
                a=q[k,reference].to_numpy();b=q[k,arm].to_numpy()
                x=a-b;obs=1e4*x.sum()/denom.sum()
                res=1e4*(w@x)/boot_n
                sd=res.std(ddof=1)
                lo,hi=np.quantile(res,[.025,.975])
                draws.append((res-obs)/sd if sd else np.zeros(reps))
                rows.append(dict(panel=group,ref=reference,control=arm,metric=k,clusters=len(q),
                    N=denom.sum(),candidate=a.sum(),control_count=b.sum(),relative_pct=(a.sum()/b.sum()-1)*100 if b.sum()else None,
                    delta=obs,sd=sd,lo=lo,hi=hi,better=int(sum(x<0)),equal=int(sum(x==0)),worse=int(sum(x>0))))
    critical=np.quantile(np.max(np.abs(np.stack(draws)),axis=0),.95)
    t=pd.DataFrame(rows);t['critical']=critical;t['sim_lo']=t.delta-critical*t.sd;t['sim_hi']=t.delta+critical*t.sd
    t['passes']=(t.sim_hi<0)&(t.sd>0)
    return t
def report(name,data,main,abl,ref='candidate'):
    s=totals(data,'panel');t=totals(data,'site');u=totals(data,'domain')
    z=contrast(data,main,ref)
    wa=contrast(data,abl,ref)if abl else None
    for label,v in [('checked',data),('totals',s),('sites',t),('domains',u),('primary',z),('ablation',wa)]:
        if v is not None:v.to_csv(OUT/(name+'-'+label+'.csv'),index=False,encoding='utf-8-sig')
    print(s[['panel','arm','N','D','A','loss','total_work_h','network_gb','mean_mem','delay_p99']].round(3).to_string(index=False))
    for table in [z,wa]:
        if table is not None:print(table[['panel','control','metric','relative_pct','delta','sim_lo','sim_hi','passes']].round(3).to_string(index=False))
    print('main endpoint gate',int(z.passes.sum()),'of',len(z),bool(z.passes.all()))
if __name__=='__main__':
    df=collect('qualification',ARMS_Q,cases())
    report('qualification',df,['short','full','early_full'],['same_greedy','no_reset'])
