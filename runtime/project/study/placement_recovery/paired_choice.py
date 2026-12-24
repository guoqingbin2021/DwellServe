"""Paired analysis. Original eight combinations use the same arrival and outage ledger."""
from decision import *
import importlib.util
script=importlib.util.spec_from_file_location("strict_launch",R/"replay.py")
launcher=importlib.util.module_from_spec(script)
script.loader.exec_module(launcher)
lock=launcher.lock
import pandas as pd
from effects import family
BASE=['base_bound','base_load','base_spread','base_risk']
PAIRS=[('joint',b)for b in BASE+['rank','spread','unpriced']]+[(b,'base_bound')for b in ['rank','spread','unpriced']]
def pull(j,a):
    if a in BASE:return old(j,a[5:])
    return read(R/'results'/f"{j['seed']}-{a}.json.gz")
def export(rows,path):
    x=pd.DataFrame(rows)
    x.to_csv(R/(path+'.csv'),index=False,encoding='utf-8-sig')
    return x
def analyze(js,arms,fetch,basename):
    records=[];exits=[];pairs=[]
    for j in js:
        ctrl=fetch(j,arms[0])
        for a in arms:
            z=fetch(j,a)
            check(z,ctrl)
            ids={k:set(v)for k,v in z['sets'].items()}
            assert all(len(v)==z[k]for k,v in ids.items())and ids['D']<=ids['E'] and ids['D']|ids['U']==ids['A']and len(ids['D']-ids['U'])==z['F']
            meta=dict(method=a,seed=j['seed'],site=j['site'],day=j['day'])
            for e in z['exits_detail']:
                n=len(e['loss']);ok=sum(x['within']for x in e['loss'])
                assert all(x['within']==(x['ttft']+x['stall']<=1.)for x in e['loss'])
                exits.append(dict(**meta,host=e['host'],t=e['t'],n=n,ok=ok,timely=ok/n if n else None,
                    ready=sum(x['ready']<=1 for x in e['loss']),promoted=sum(x['promoted']for x in e['loss'])))
            v={k:z[k]for k in 'N A D U F E D_not_pre_late exits loss within exposed_exits onsite promoted ready1 calls R total_work_h mean_mem peak charged_network_gb ttft_p99 seconds reset_decisions reset_moved evict digest timing_digest place_hash plan_hash'.split()}
            g=z['interruptions']
            v.update(gen=len(g),gen_ok=sum(x['within']for x in g),complete=sum(x['p']==x['committed']for x in g),
                     gpu_h=z['R']+z['total_work_h'],cohost=z['counts'].get('cohost',0),p99=z.get('decision_p99',None),**z.get('picks2',{}))
            records.append(dict(**meta,**v))
            for key in ('A','D'):
                before=set(ctrl['sets'][key]);after=ids[key]
                pairs.append(dict(**meta,key=key,removed=len(before-after),added=len(after-before),overlap=len(before&after),
                    became_exposed=len((after-before)-set(ctrl['sets']['E'])),avoided_exposure=len((before-after)-ids['E'])))
    df=export(records,basename+'jobs')
    export(exits,basename+'exits');export(pairs,basename+'overlap')
    rows=[]
    for a,m in df.groupby('method'):
        for site,t in [('all',m)]+list(m.groupby('site')):
            v={k:t[k].sum(min_count=1)for k in 'N D A U F E D_not_pre_late calls loss within exposed_exits exits ready1 promoted gen gen_ok complete gpu_h R total_work_h charged_network_gb seconds cohost evict reset_decisions reset_moved calls_made cohost_any switched_by_price sum_p'.split() if k in t}
            rows.append(dict(method=a,site=site,**v,ttft=t.ttft_p99.median()*1000,peak=t.peak.max(),mem=t.mean_mem.mean(),
                exit_ok=100*t.onsite.sum()/t.exposed_exits.sum(),p99=t.p99.dropna().median()if t.p99.notna().any()else None))
    out=export(rows,basename+'summary')
    print(out[out.site=='all'][['method','N','D','A','F','U','loss','exit_ok','gpu_h','charged_network_gb','mem','cohost','reset_moved','switched_by_price']].round(2).to_string(index=False))
    return df
def infer(df,pairs,measures,seed,name):
    v=df.pivot(index='seed',columns='method',values=['N']+measures)
    assert not v.isna().any().any()and v.N.nunique(axis=1).max()==1
    dt=pd.to_datetime(df.groupby('seed').day.first().loc[v.index])
    out=[]
    for days in [1,7]:
        q=pd.get_dummies((dt-dt.min()).dt.days//days,dtype=float).to_numpy().T
        n=len(q);w=np.random.default_rng(seed).multinomial(n,[1/n]*n,size=30000)
        labels=[];vals=[]
        for a,b in pairs:
            for k in measures:
                labels.append(dict(block=days,method=a,reference=b,metric=k))
                vals.append(q@(v[k,a]-v[k,b]).to_numpy())
        out.extend(family(labels,np.stack(vals,axis=1),q@v.N.iloc[:,0].to_numpy(),w))
    z=export(out,name)
    return z
if __name__=='__main__':
    m=lock()
    df=analyze(m['jobs'],BASE+list(ARMS),pull,'')
    t=infer(df,PAIRS,['D','A'],513685,'intervals')
    infer(df,PAIRS,['U','F','E','D_not_pre_late','gpu_h','charged_network_gb'],513685,'secondary')
    print(t[t.block==1][['method','reference','metric','total','per10k','low','high']].round(2).to_string(index=False))


